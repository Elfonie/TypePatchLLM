// Live Ghidra CodeBrowser bridge: extracts current program, queries local TypePatch daemon, and applies patches.
//@category TypePatch

import ghidra.app.script.GhidraScript;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;

public class TypePatchLive extends GhidraScript {

    @Override
    protected void run() throws Exception {
        String defaultUrl = System.getenv("TYPEPATCH_DAEMON_URL");
        if (defaultUrl == null || defaultUrl.isBlank()) {
            defaultUrl = "http://127.0.0.1:8765";
        }
        String daemonUrl = defaultUrl;
        if (!isRunningHeadless()) {
            daemonUrl = askString("TypePatch Daemon URL", "Daemon base URL:", defaultUrl);
        }
        daemonUrl = daemonUrl.replaceAll("/+$", "");

        Path workDir = Files.createTempDirectory("typepatch_live_");
        Path extractedPath = workDir.resolve("extracted.json");
        Path planPath = workDir.resolve("plan.json");

        try {
            println("TypePatchLive: extracting decompiled functions...");
            runScript("TypePatchExtract.java", new String[] { extractedPath.toString() });

            String extractedJson = Files.readString(extractedPath, StandardCharsets.UTF_8);
            println("TypePatchLive: sending functions to " + daemonUrl + "/analyze_binary ...");

            long timeoutMinutes = 1440L;
            String envTimeout = System.getenv("TYPEPATCH_TIMEOUT_MINUTES");
            if (envTimeout != null && !envTimeout.isBlank()) {
                try {
                    long parsed = Long.parseLong(envTimeout.trim());
                    if (parsed > 0L) {
                        timeoutMinutes = parsed;
                    }
                } catch (NumberFormatException ignored) {
                }
            }

            HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(10))
                .build();
            HttpRequest req = HttpRequest.newBuilder()
                .uri(URI.create(daemonUrl + "/analyze_binary"))
                .timeout(Duration.ofMinutes(timeoutMinutes))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(extractedJson, StandardCharsets.UTF_8))
                .build();

            HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            if (resp.statusCode() < 200 || resp.statusCode() >= 300) {
                throw new RuntimeException(
                    "TypePatch daemon returned HTTP " + resp.statusCode() + ": " + resp.body()
                );
            }

            Files.writeString(planPath, resp.body(), StandardCharsets.UTF_8);
            println("TypePatchLive: applying stitched plan to Ghidra database...");
            runScript("TypePatchApply.java", new String[] { planPath.toString() });
            println("TypePatchLive: done!");
        } finally {
            Files.deleteIfExists(extractedPath);
            Files.deleteIfExists(planPath);
            Files.deleteIfExists(workDir);
        }
    }
}
