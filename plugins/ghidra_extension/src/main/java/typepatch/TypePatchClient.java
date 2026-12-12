package typepatch;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/** HTTP client talking to TypePatch Python daemon (/health, /analyze_function, /analyze_binary). */
public class TypePatchClient {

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

    public String getBaseUrl() {
        return baseUrl;
    }

    public JsonObject health() throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/health"))
            .timeout(Duration.ofSeconds(10))
            .GET()
            .build();
        HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() < 200 || resp.statusCode() >= 300) {
            throw new IOException("TypePatch daemon /health failed HTTP " + resp.statusCode() + ": " + resp.body());
        }
        return JsonParser.parseString(resp.body()).getAsJsonObject();
    }

    public JsonObject analyzeFunction(JsonObject payload) throws IOException, InterruptedException {
        return postJson("/analyze_function", payload, Duration.ofMinutes(3));
    }

    public JsonObject analyzeBinary(JsonObject payload) throws IOException, InterruptedException {
        return postJson("/analyze_binary", payload, Duration.ofMinutes(30));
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
