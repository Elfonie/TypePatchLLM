package typepatch;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import ghidra.util.task.TaskMonitor;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/** HTTP client talking to TypePatch Python daemon (/health, /analyze_function, /analyze_binary, /analyze_binary_async). */
public class TypePatchClient {

    private static final long DEFAULT_TIMEOUT_MINUTES = 1440L;
    private final String baseUrl;
    private final HttpClient http;
    private final Gson gson = new GsonBuilder().disableHtmlEscaping().create();

    public TypePatchClient(String baseUrl) {
        String resolved = (baseUrl != null && !baseUrl.isBlank()) ? baseUrl : defaultBaseUrl();
        this.baseUrl = resolved.replaceAll("/+$", "");
        this.http = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10))
            .build();
    }

    public static String defaultBaseUrl() {
        String prop = System.getProperty("typepatch.daemon.url");
        if (prop != null && !prop.isBlank()) {
            return prop.trim();
        }
        String env = System.getenv("TYPEPATCH_DAEMON_URL");
        if (env != null && !env.isBlank()) {
            return env.trim();
        }
        return "http://127.0.0.1:8765";
    }

    public static Duration resolveBinaryTimeout() {
        String raw = System.getProperty("typepatch.timeout.minutes");
        if (raw == null || raw.isBlank()) {
            raw = System.getenv("TYPEPATCH_TIMEOUT_MINUTES");
        }
        if (raw != null && !raw.isBlank()) {
            try {
                long mins = Long.parseLong(raw.trim());
                if (mins > 0L) {
                    return Duration.ofMinutes(mins);
                }
            } catch (NumberFormatException ignored) {
            }
        }
        return Duration.ofMinutes(DEFAULT_TIMEOUT_MINUTES);
    }

    public String getBaseUrl() {
        return baseUrl;
    }

    public JsonObject health() throws IOException, InterruptedException {
        return getJson("/health", Duration.ofSeconds(10));
    }

    public JsonObject analyzeFunction(JsonObject payload) throws IOException, InterruptedException {
        return postJson("/analyze_function", payload, Duration.ofMinutes(5));
    }

    public JsonObject analyzeBinary(JsonObject payload) throws IOException, InterruptedException {
        return postJson("/analyze_binary", payload, resolveBinaryTimeout());
    }

    /**
     * Submit an async whole-binary analysis job and poll until completion or TaskMonitor cancellation,
     * with no fixed 30-minute wall-clock cutoff for large binaries. Falls back to /analyze_binary
     * automatically if connected to an older daemon without async job routes.
     */
    public JsonObject analyzeBinaryAsync(JsonObject payload, TaskMonitor monitor)
            throws IOException, InterruptedException {
        HttpRequest submitReq = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/analyze_binary_async"))
            .timeout(Duration.ofSeconds(60))
            .header("Content-Type", "application/json; charset=utf-8")
            .POST(HttpRequest.BodyPublishers.ofString(gson.toJson(payload)))
            .build();
        HttpResponse<String> submitResp = http.send(submitReq, HttpResponse.BodyHandlers.ofString());
        if (submitResp.statusCode() == 404) {
            return analyzeBinary(payload);
        }
        if (submitResp.statusCode() < 200 || submitResp.statusCode() >= 300) {
            throw new IOException(
                "TypePatch daemon /analyze_binary_async HTTP "
                    + submitResp.statusCode()
                    + ": "
                    + submitResp.body()
            );
        }

        JsonObject startObj = JsonParser.parseString(submitResp.body()).getAsJsonObject();
        if (!startObj.has("job_id") || startObj.get("job_id").isJsonNull()) {
            throw new IOException("TypePatch daemon /analyze_binary_async missing job_id: " + submitResp.body());
        }
        String jobId = startObj.get("job_id").getAsString();
        int initialTotal = startObj.has("total") ? startObj.get("total").getAsInt() : 1;
        if (monitor != null) {
            monitor.setIndeterminate(false);
            monitor.initialize(Math.max(1, initialTotal));
            monitor.setMessage("Inferring 0/" + initialTotal + " functions...");
        }

        int lastCompleted = -1;
        int consecutivePollErrors = 0;
        while (true) {
            if (monitor != null && monitor.isCancelled()) {
                cancelJobQuietly(jobId);
                return null;
            }
            try {
                Thread.sleep(1000L);
            } catch (InterruptedException ex) {
                if (monitor != null && monitor.isCancelled()) {
                    cancelJobQuietly(jobId);
                    return null;
                }
                throw ex;
            }

            JsonObject jobObj;
            try {
                jobObj = getJson("/jobs/" + jobId, Duration.ofSeconds(15));
                consecutivePollErrors = 0;
            } catch (IOException ex) {
                consecutivePollErrors++;
                if (consecutivePollErrors <= 3) {
                    continue;
                }
                throw ex;
            } catch (InterruptedException ex) {
                if (monitor != null && monitor.isCancelled()) {
                    cancelJobQuietly(jobId);
                    return null;
                }
                throw ex;
            }
            if (monitor != null && monitor.isCancelled()) {
                cancelJobQuietly(jobId);
                return null;
            }
            String status = (jobObj.has("status") && !jobObj.get("status").isJsonNull())
                ? jobObj.get("status").getAsString()
                : "running";
            String phase = (jobObj.has("phase") && !jobObj.get("phase").isJsonNull())
                ? jobObj.get("phase").getAsString()
                : "inferring";
            int completed = (jobObj.has("completed") && !jobObj.get("completed").isJsonNull())
                ? jobObj.get("completed").getAsInt()
                : 0;
            int total = Math.max(
                1,
                (jobObj.has("total") && !jobObj.get("total").isJsonNull()) ? jobObj.get("total").getAsInt() : initialTotal
            );
            int skipped = (jobObj.has("skipped") && !jobObj.get("skipped").isJsonNull())
                ? jobObj.get("skipped").getAsInt()
                : 0;

            if (monitor != null) {
                if (completed != lastCompleted) {
                    monitor.setProgress(Math.min(completed, total));
                    lastCompleted = completed;
                }
                if ("stitching".equals(phase)) {
                    monitor.setMessage("Stitching cross-function structs...");
                } else {
                    String skipNote = skipped > 0 ? (" (" + skipped + " skipped)") : "";
                    monitor.setMessage("Inferring " + completed + "/" + total + " functions" + skipNote + "...");
                }
            }

            if ("done".equals(status)) {
                return (jobObj.has("plan") && jobObj.get("plan").isJsonObject())
                    ? jobObj.getAsJsonObject("plan")
                    : null;
            }
            if ("cancelled".equals(status)) {
                return null;
            }
            if ("error".equals(status)) {
                String err = (jobObj.has("error") && !jobObj.get("error").isJsonNull())
                    ? jobObj.get("error").getAsString()
                    : "Unknown daemon error";
                throw new IOException("TypePatch sweep error: " + err);
            }
        }
    }

    private void cancelJobQuietly(String jobId) {
        try {
            HttpRequest cancelReq = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + "/jobs/" + jobId + "/cancel"))
                .timeout(Duration.ofSeconds(5))
                .POST(HttpRequest.BodyPublishers.noBody())
                .build();
            http.send(cancelReq, HttpResponse.BodyHandlers.discarding());
        } catch (Exception ignored) {
        }
    }

    private JsonObject getJson(String path, Duration timeout) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + path))
            .timeout(timeout)
            .GET()
            .build();
        HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() < 200 || resp.statusCode() >= 300) {
            throw new IOException("TypePatch daemon " + path + " failed HTTP " + resp.statusCode() + ": " + resp.body());
        }
        return JsonParser.parseString(resp.body()).getAsJsonObject();
    }

    private JsonObject postJson(String path, JsonObject payload, Duration timeout)
            throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + path))
            .timeout(timeout)
            .header("Content-Type", "application/json; charset=utf-8")
            .POST(HttpRequest.BodyPublishers.ofString(gson.toJson(payload)))
            .build();
        HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() < 200 || resp.statusCode() >= 300) {
            throw new IOException("TypePatch daemon " + path + " HTTP " + resp.statusCode() + ": " + resp.body());
        }
        return JsonParser.parseString(resp.body()).getAsJsonObject();
    }
}
