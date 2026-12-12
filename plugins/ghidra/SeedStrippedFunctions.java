// Pre-script: seed stripped function entrypoints from raw RVAs (no names, no types) so Ghidra
// discovers static-linked library functions without symbol-table leakage.
//@category TypePatch

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;

public class SeedStrippedFunctions extends GhidraScript {

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 1) {
            throw new IllegalArgumentException("Usage: SeedStrippedFunctions <seed_rvas.json>");
        }

        String raw = Files.readString(Paths.get(args[0]), StandardCharsets.UTF_8);
        JsonObject root = new Gson().fromJson(raw, JsonObject.class);
        long baseOffset = currentProgram.getImageBase().getOffset();
        JsonArray rvas = root.getAsJsonArray("rvas");
        if (rvas == null) {
            return;
        }

        int created = 0;
        for (JsonElement el : rvas) {
            if (monitor.isCancelled()) {
                break;
            }
            String hex = el.getAsString().trim();
            long rva = Long.decode(hex);
            Address addr = currentProgram.getAddressFactory().getDefaultAddressSpace().getAddress(baseOffset + rva);
            if (getFunctionAt(addr) == null) {
                if (getInstructionAt(addr) == null) {
                    disassemble(addr);
                }
                if (createFunction(addr, null) != null) {
                    created++;
                }
            }
        }
        println("SeedStrippedFunctions created " + created + " stripped FUN_ entrypoints.");
    }
}
