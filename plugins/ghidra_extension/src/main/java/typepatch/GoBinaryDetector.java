package typepatch;

import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Program;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;

/** Fast pre-flight detector for Go binaries (unsupported in TypePatch v1.0). */
public final class GoBinaryDetector {

    private GoBinaryDetector() {
    }

    public static List<String> detectIndicators(Program program) {
        List<String> hits = new ArrayList<>();
        if (program == null) {
            return hits;
        }
        for (MemoryBlock block : program.getMemory().getBlocks()) {
            String low = block.getName().toLowerCase();
            if (low.contains("gopclntab") || low.contains("go.buildinfo") || low.contains("typelink")) {
                hits.add("section:" + block.getName());
            }
        }
        int rtCount = 0;
        FunctionIterator it = program.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function fn = it.next();
            String name = fn.getName();
            if ("runtime.gopanic".equals(name) || "runtime.schedinit".equals(name) || "runtime.morestack".equals(name)) {
                rtCount++;
                hits.add("fn:" + name);
                if (rtCount >= 2) {
                    break;
                }
            }
        }
        return hits;
    }

    public static boolean isGoProgram(Program program) {
        List<String> hits = detectIndicators(program);
        for (String h : hits) {
            String low = h.toLowerCase();
            if (low.contains("gopclntab") || low.contains("go.buildinfo")) {
                return true;
            }
        }
        return hits.size() >= 2;
    }
}
