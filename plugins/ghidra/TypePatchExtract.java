// Extract per-function canonicalized C, [base + offset] accesses, call bindings, and clues for TypePatch.
//@category TypePatch

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.decompiler.DecompiledFunction;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSpace;
import ghidra.program.model.data.DataType;
import ghidra.program.model.data.Pointer;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.FunctionManager;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.pcode.HighFunction;
import ghidra.program.model.pcode.HighSymbol;
import ghidra.program.model.pcode.HighVariable;
import ghidra.program.model.pcode.LocalSymbolMap;
import ghidra.program.model.pcode.PcodeOp;
import ghidra.program.model.pcode.PcodeOpAST;
import ghidra.program.model.pcode.Varnode;
import ghidra.program.model.symbol.Reference;

import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class TypePatchExtract extends GhidraScript {

    private static final Set<String> CRT_SKIP_EXACT = Set.of(
        "_start", "_init", "_fini", "_DT_INIT", "_DT_FINI", "_INIT_0", "_FINI_0",
        "entry", "deregister_tm_clones", "register_tm_clones", "frame_dummy",
        "_dl_relocate_static_pie", "__do_global_dtors_aux", "__do_global_ctors_aux",
        "__libc_csu_init", "__libc_csu_fini", "__stack_chk_fail_local", "atexit"
    );

    private static final Pattern DEREF_OFFSET_RE = Pattern.compile(
        "\\*\\(\\s*([A-Za-z_][A-Za-z0-9_\\s\\*]*)\\*\\s*\\)\\(\\s*(?:\\([A-Za-z_][A-Za-z0-9_\\s\\*]*\\)\\s*)?(p\\d+|v\\d+)\\s*(?:([+-])\\s*(-?(?:0x[0-9a-fA-F]+|\\d+)))?\\s*\\)"
    );

    private static final class AccessAgg {
        final String base;
        final long offset;
        int size;
        String rawType;
        boolean read;
        boolean write;

        AccessAgg(String base, long offset, int size, String rawType) {
            this.base = base;
            this.offset = offset;
            this.size = size;
            this.rawType = rawType;
        }

        String mode() {
            if (read && write) {
                return "RW";
            }
            return write ? "W" : "R";
        }
    }

    private static final class BaseOffset {
        final String base;
        final long offset;

        BaseOffset(String base, long offset) {
            this.base = base;
            this.offset = offset;
        }
    }

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 1) {
            throw new IllegalArgumentException(
                "Usage: TypePatchExtract <output_json_path> [--max-functions N] [--include-all]"
            );
        }

        String outPath = args[0];
        int maxFunctions = Integer.MAX_VALUE;
        boolean includeAll = false;
        for (int i = 1; i < args.length; i++) {
            if ("--include-all".equals(args[i])) {
                includeAll = true;
            } else if ("--max-functions".equals(args[i]) && i + 1 < args.length) {
                maxFunctions = Integer.parseInt(args[++i]);
            }
        }

        String arch = detectArch();
        String abi = detectAbi();
        int bitness = currentProgram.getDefaultPointerSize() * 8;

        DecompInterface decomp = new DecompInterface();
        DecompileOptions opts = new DecompileOptions();
        decomp.setOptions(opts);
        decomp.toggleCCode(true);
        decomp.toggleSyntaxTree(true);
        decomp.setSimplificationStyle("decompile");
        if (!decomp.openProgram(currentProgram)) {
            throw new RuntimeException("Failed to open program in DecompInterface: " + decomp.getLastMessage());
        }

        JsonArray funcsArray = new JsonArray();
        try {
            FunctionManager funcMgr = currentProgram.getFunctionManager();
            List<Function> targets = new ArrayList<>();
            FunctionIterator it = funcMgr.getFunctions(true);
            while (it.hasNext()) {
                Function f = it.next();
                if (f.isExternal() || f.isThunk()) {
                    continue;
                }
                if (!includeAll && isCrtBoilerplate(f)) {
                    continue;
                }
                targets.add(f);
            }

            // Collect all internal function addresses so caller_bindings cover extracted callees even when --max-functions skips uncompilable stubs.
            Set<String> candidateAddrs = new HashSet<>();
            for (Function f : targets) {
                candidateAddrs.add(hexAddr(f.getEntryPoint()));
            }

            int count = 0;
            int extractErrors = 0;
            for (Function func : targets) {
                if (monitor.isCancelled() || count >= maxFunctions) {
                    break;
                }
                try {
                    DecompileResults res = decomp.decompileFunction(func, 30, monitor);
                    if (res == null || !res.decompileCompleted()) {
                        continue;
                    }
                    HighFunction hf = res.getHighFunction();
                    DecompiledFunction df = res.getDecompiledFunction();
                    if (hf == null || df == null) {
                        continue;
                    }

                    JsonObject fnObj = extractFunction(func, hf, df, arch, abi, bitness, candidateAddrs);
                    if (fnObj != null) {
                        funcsArray.add(fnObj);
                        count++;
                    }
                } catch (Exception ex) {
                    extractErrors++;
                    println("TypePatchExtract warning: skipped " + func.getName() + ": " + ex.getMessage());
                }
            }
            if (extractErrors > 0) {
                println("TypePatchExtract completed with " + extractErrors + " skipped function(s).");
            }
        } finally {
            decomp.dispose();
        }

        JsonObject root = new JsonObject();
        root.addProperty("arch", arch);
        root.addProperty("abi", abi);
        root.addProperty("bitness", bitness);
        root.add("functions", funcsArray);

        Gson gson = new GsonBuilder().setPrettyPrinting().disableHtmlEscaping().create();
        try (FileWriter fw = new FileWriter(outPath, StandardCharsets.UTF_8)) {
            gson.toJson(root, fw);
        }
        println("TypePatchExtract wrote " + funcsArray.size() + " functions to " + outPath);
    }

    private String detectArch() {
        String proc = currentProgram.getLanguage().getProcessor().toString().toLowerCase();
        int ptrBytes = currentProgram.getDefaultPointerSize();
        if (proc.contains("aarch64") || proc.contains("arm64")) {
            return "arm64";
        }
        if (proc.contains("arm")) {
            return ptrBytes == 8 ? "arm64" : "arm32";
        }
        if (proc.contains("mips")) {
            return ptrBytes == 8 ? "mips64" : "mips32";
        }
        if (proc.contains("powerpc") || proc.contains("ppc")) {
            return ptrBytes == 8 ? "ppc64" : "ppc32";
        }
        if (proc.contains("riscv")) {
            return ptrBytes == 8 ? "riscv64" : "riscv32";
        }
        if (proc.contains("x86")) {
            return ptrBytes == 8 ? "x64" : "x86";
        }
        return proc;
    }

    private String detectAbi() {
        String fmt = currentProgram.getExecutableFormat();
        if (fmt != null && fmt.toLowerCase().contains("pe")) {
            return "msvc";
        }
        String arch = detectArch();
        if ("arm64".equals(arch)) {
            return "aapcs64";
        }
        if ("arm32".equals(arch)) {
            return "eabi";
        }
        if ("mips32".equals(arch)) {
            return "o32";
        }
        if ("mips64".equals(arch)) {
            return "n64";
        }
        return "sysv";
    }

    private static String hexAddr(Address addr) {
        return "0x" + Long.toHexString(addr.getOffset());
    }

    private static boolean isCrtBoilerplate(Function f) {
        String name = f.getName();
        if (CRT_SKIP_EXACT.contains(name)) {
            return true;
        }
        if (name.startsWith("__libc_") || name.startsWith("__do_global_") || name.startsWith("__security_")
            || name.startsWith("__scrt_") || name.startsWith("_RTC_")) {
            return true;
        }
        // Skip tiny compiler stubs with no instructions/body.
        return f.getBody().getNumAddresses() < 2;
    }

    private JsonObject extractFunction(
        Function func,
        HighFunction hf,
        DecompiledFunction df,
        String arch,
        String abi,
        int bitness,
        Set<String> candidateAddrs
    ) {
        String fnAddr = hexAddr(func.getEntryPoint());
        String beforeC = df.getC();
        String rawSig = df.getSignature() != null ? df.getSignature() : "";
        LocalSymbolMap symMap = hf.getLocalSymbolMap();

        List<String> params = new ArrayList<>();
        List<String> locals = new ArrayList<>();
        Map<String, String> varMap = new LinkedHashMap<>();
        Map<String, String> origToCanon = new HashMap<>();

        int numParams = symMap.getNumParams();
        for (int i = 0; i < numParams; i++) {
            HighSymbol psym = symMap.getParamSymbol(i);
            if (psym == null || psym.getName() == null || psym.getName().isEmpty()) {
                continue;
            }
            String canon = "p" + i;
            String orig = psym.getName();
            params.add(canon);
            varMap.put(canon, orig);
            origToCanon.put(orig, canon);
        }

        List<HighSymbol> localSyms = new ArrayList<>();
        Iterator<HighSymbol> symIt = symMap.getSymbols();
        while (symIt.hasNext()) {
            HighSymbol hs = symIt.next();
            if (hs == null || hs.isParameter() || hs.isGlobal()) {
                continue;
            }
            String name = hs.getName();
            if (name == null || name.isEmpty() || origToCanon.containsKey(name)) {
                continue;
            }
            localSyms.add(hs);
        }
        localSyms.sort(Comparator.comparing(HighSymbol::getName));

        int localIdx = 0;
        for (HighSymbol hs : localSyms) {
            String canon = "v" + localIdx++;
            String orig = hs.getName();
            locals.add(canon);
            varMap.put(canon, orig);
            origToCanon.put(orig, canon);
        }

        // Canonicalize identifiers and common Ghidra primitive names in C text.
        String canonCode = canonicalizeC(beforeC, origToCanon);
        canonCode = canonCode.replaceFirst(
            "(?<![A-Za-z0-9_])" + Pattern.quote(func.getName()) + "(?=\\s*\\()",
            Matcher.quoteReplacement("fn_" + Long.toHexString(func.getEntryPoint().getOffset()))
        );

        // Extract [base + offset] accesses via P-code AST and supplement with canonicalized C patterns.
        Map<String, AccessAgg> accessMap = new TreeMap<>();
        Set<String> flags = new LinkedHashSet<>();

        List<JsonObject> callerBindings = new ArrayList<>();
        Set<String> seenBindings = new HashSet<>();
        Set<String> stringClues = new LinkedHashSet<>();

        Iterator<PcodeOpAST> opIt = hf.getPcodeOps();
        while (opIt.hasNext()) {
            PcodeOpAST op = opIt.next();
            int opcode = op.getOpcode();

            if (opcode == PcodeOp.LOAD && op.getNumInputs() >= 2 && op.getOutput() != null) {
                BaseOffset bo = resolveBaseOffset(op.getInput(1), origToCanon, new HashSet<>());
                if (bo != null && bo.offset >= 0) {
                    int sz = Math.max(1, op.getOutput().getSize());
                    String rtype = normalizeDataTypeName(
                        op.getOutput().getHigh() != null ? op.getOutput().getHigh().getDataType() : null,
                        sz
                    );
                    recordAccess(accessMap, bo.base, bo.offset, sz, rtype, true, false);
                }
            } else if (opcode == PcodeOp.STORE && op.getNumInputs() >= 3) {
                BaseOffset bo = resolveBaseOffset(op.getInput(1), origToCanon, new HashSet<>());
                if (bo != null && bo.offset >= 0) {
                    Varnode val = op.getInput(2);
                    int sz = Math.max(1, val.getSize());
                    String rtype = normalizeDataTypeName(
                        val.getHigh() != null ? val.getHigh().getDataType() : null,
                        sz
                    );
                    recordAccess(accessMap, bo.base, bo.offset, sz, rtype, false, true);
                }
            } else if (opcode == PcodeOp.CALL && op.getNumInputs() >= 1) {
                Address targetAddr = op.getInput(0).getAddress();
                if (targetAddr != null) {
                    Function callee = currentProgram.getFunctionManager().getFunctionAt(targetAddr);
                    if (callee != null) {
                        if (callee.isThunk()) {
                            Function thunked = callee.getThunkedFunction(true);
                            if (thunked != null) {
                                callee = thunked;
                            }
                        }
                        if (!callee.isExternal()) {
                            String calleeHex = hexAddr(callee.getEntryPoint());
                            if (candidateAddrs.contains(calleeHex)) {
                                for (int arg = 1; arg < op.getNumInputs(); arg++) {
                                    Varnode argVn = op.getInput(arg);
                                    String dstParam = "p" + (arg - 1);
                                    String srcVar = resolveExactVar(argVn, origToCanon, new HashSet<>());
                                    if (srcVar != null) {
                                        String bkey = fnAddr + "|" + calleeHex + "|var|" + srcVar + "|" + dstParam;
                                        if (seenBindings.add(bkey)) {
                                            JsonObject bObj = new JsonObject();
                                            bObj.addProperty("caller", fnAddr);
                                            bObj.addProperty("callee", calleeHex);
                                            bObj.addProperty("src_var", srcVar);
                                            bObj.addProperty("dst_param", dstParam);
                                            bObj.addProperty("kind", "var");
                                            callerBindings.add(bObj);
                                        }
                                    } else {
                                        BaseOffset fieldLoad = resolveLoadBaseOffset(argVn, origToCanon, new HashSet<>());
                                        if (fieldLoad != null && fieldLoad.offset >= 0L && fieldLoad.offset <= 0x100000L) {
                                            String bkey = fnAddr + "|" + calleeHex + "|field_load|" + fieldLoad.base + "|" + fieldLoad.offset + "|" + dstParam;
                                            if (seenBindings.add(bkey)) {
                                                JsonObject bObj = new JsonObject();
                                                bObj.addProperty("caller", fnAddr);
                                                bObj.addProperty("callee", calleeHex);
                                                bObj.addProperty("src_var", "");
                                                bObj.addProperty("dst_param", dstParam);
                                                bObj.addProperty("kind", "field_load");
                                                bObj.addProperty("src_base", fieldLoad.base);
                                                bObj.addProperty("src_off", fieldLoad.offset);
                                                callerBindings.add(bObj);
                                            }
                                        } else {
                                            BaseOffset subObj = resolveBaseOffset(argVn, origToCanon, new HashSet<>());
                                            if (subObj != null && subObj.offset > 0L && subObj.offset <= 0x100000L) {
                                                String bkey = fnAddr + "|" + calleeHex + "|subobject_addr|" + subObj.base + "|" + subObj.offset + "|" + dstParam;
                                                if (seenBindings.add(bkey)) {
                                                    JsonObject bObj = new JsonObject();
                                                    bObj.addProperty("caller", fnAddr);
                                                    bObj.addProperty("callee", calleeHex);
                                                    bObj.addProperty("src_var", "");
                                                    bObj.addProperty("dst_param", dstParam);
                                                    bObj.addProperty("kind", "subobject_addr");
                                                    bObj.addProperty("src_base", subObj.base);
                                                    bObj.addProperty("src_off", subObj.offset);
                                                    callerBindings.add(bObj);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (opcode == PcodeOp.CALLIND && op.getNumInputs() >= 1) {
                if (isVtableDispatchTarget(op.getInput(0), new HashSet<>())) {
                    flags.add("vtable_slot_call");
                }
            }

            // Collect constant address string references inside P-code ops.
            for (int i = 0; i < op.getNumInputs(); i++) {
                Varnode in = op.getInput(i);
                if (in != null && in.isConstant() && Long.compareUnsigned(in.getOffset(), 0x1000L) > 0) {
                    maybeAddStringAtOffset(in.getOffset(), stringClues);
                }
            }
        }

        // Supplement with regex derefs in canonicalized C in case decompiler folded pointer arithmetic.
        Matcher dm = DEREF_OFFSET_RE.matcher(canonCode);
        while (dm.find()) {
            String rawTy = normalizeCStyleType(dm.group(1));
            String base = dm.group(2);
            String sign = dm.group(3);
            String offStr = dm.group(4);
            long off = parseSignedOffsetLiteral(offStr, sign, bitness);
            if (off >= 0L && off <= 0x100000L && (params.contains(base) || locals.contains(base))) {
                int sz = inferSizeFromCanonicalType(rawTy, bitness / 8);
                String key = base + "|" + String.format("%016x", off);
                if (!accessMap.containsKey(key)) {
                    recordAccess(accessMap, base, off, sz, rawTy, true, false);
                }
            }
        }

        if (canonCode.contains("while (") || canonCode.contains("for (") || canonCode.contains("do {")) {
            flags.add("has_loop");
        }
        if (Pattern.compile("\\b(?:f32|f64|float|double)\\b").matcher(canonCode).find()) {
            flags.add("uses_float");
        }

        // Collect instruction-level string references in function body.
        InstructionIterator instIt = currentProgram.getListing().getInstructions(func.getBody(), true);
        while (instIt.hasNext()) {
            Instruction ins = instIt.next();
            for (Reference ref : ins.getReferencesFrom()) {
                maybeAddStringAtAddress(ref.getToAddress(), stringClues);
            }
        }

        // Collect caller / callee display summaries.
        Set<String> callers = new LinkedHashSet<>();
        for (Function cf : func.getCallingFunctions(monitor)) {
            if (!cf.isExternal() && !cf.isThunk()) {
                callers.add(cf.getName() + "(" + hexAddr(cf.getEntryPoint()) + ")");
            }
        }
        Set<String> callees = new LinkedHashSet<>();
        for (Function cf : func.getCalledFunctions(monitor)) {
            Function resolved = cf.isThunk() ? cf.getThunkedFunction(true) : cf;
            if (resolved == null) {
                resolved = cf;
            }
            callees.add(resolved.getName());
        }

        JsonArray accessesArr = new JsonArray();
        for (AccessAgg agg : accessMap.values()) {
            JsonObject ao = new JsonObject();
            ao.addProperty("base", agg.base);
            ao.addProperty("offset", agg.offset);
            ao.addProperty("size", agg.size);
            ao.addProperty("raw_type", agg.rawType);
            ao.addProperty("mode", agg.mode());
            accessesArr.add(ao);
        }

        JsonObject graphObj = new JsonObject();
        graphObj.add("callers", toJsonArray(callers));
        graphObj.add("callees", toJsonArray(callees));
        graphObj.add("strings", toJsonArray(stringClues));
        JsonArray bindArr = new JsonArray();
        for (JsonObject bo : callerBindings) {
            bindArr.add(bo);
        }
        graphObj.add("caller_bindings", bindArr);

        JsonObject varMapObj = new JsonObject();
        for (Map.Entry<String, String> e : varMap.entrySet()) {
            varMapObj.addProperty(e.getKey(), e.getValue());
        }

        JsonObject fnObj = new JsonObject();
        fnObj.addProperty("addr", fnAddr);
        fnObj.addProperty("name", func.getName());
        fnObj.addProperty("arch", arch);
        fnObj.addProperty("abi", abi);
        fnObj.addProperty("bitness", bitness);
        fnObj.addProperty("raw_signature", rawSig);
        fnObj.addProperty("before_c", beforeC);
        fnObj.addProperty("code", canonCode);
        fnObj.add("params", toJsonArray(params));
        fnObj.add("locals", toJsonArray(locals));
        fnObj.add("accesses", accessesArr);
        fnObj.add("flags", toJsonArray(flags));
        fnObj.add("graph", graphObj);
        fnObj.add("var_map", varMapObj);
        return fnObj;
    }

    private void recordAccess(
        Map<String, AccessAgg> accessMap,
        String base,
        long offset,
        int size,
        String rawType,
        boolean isRead,
        boolean isWrite
    ) {
        if (offset < 0L || offset > 0x100000L) {
            return;
        }
        String key = base + "|" + String.format("%016x", offset);
        AccessAgg agg = accessMap.get(key);
        if (agg == null) {
            agg = new AccessAgg(base, offset, size, rawType);
            accessMap.put(key, agg);
        } else if (size > agg.size) {
            agg.size = size;
            agg.rawType = rawType;
        }
        if (isRead) {
            agg.read = true;
        }
        if (isWrite) {
            agg.write = true;
        }
    }

    private static long signedConstantOffset(Varnode vn) {
        long raw = vn.getOffset();
        int bits = vn.getSize() * 8;
        if (bits > 0 && bits < 64) {
            return (raw << (64 - bits)) >> (64 - bits);
        }
        return raw;
    }

    private static long parseSignedOffsetLiteral(String offStr, String sign, int bitness) {
        if (offStr == null) {
            return 0L;
        }
        // The literal itself may carry a sign (PPC SDA decompiler output: "v0 + -0x5e12").
        boolean literalNegative = offStr.startsWith("-");
        String magnitude = literalNegative ? offStr.substring(1) : offStr;
        long off;
        try {
            if (magnitude.toLowerCase().startsWith("0x")) {
                off = Long.parseUnsignedLong(magnitude.substring(2), 16);
                if (bitness == 32 && (off & 0x80000000L) != 0L && (off >>> 32) == 0L) {
                    off = (int) off;
                }
            } else {
                off = Long.parseLong(magnitude, 10);
            }
        } catch (NumberFormatException ex) {
            return Long.MIN_VALUE;
        }
        // A "-" operator on an already-negative literal cancels ("v0 - -0x10" == v0 + 0x10).
        if (literalNegative ^ "-".equals(sign)) {
            if (off == Long.MIN_VALUE) {
                return Long.MIN_VALUE;
            }
            off = -off;
        }
        return off;
    }

    private BaseOffset resolveBaseOffset(Varnode vn, Map<String, String> origToCanon, Set<Varnode> seen) {
        if (vn == null || !seen.add(vn)) {
            return null;
        }
        String direct = varnodeToCanon(vn, origToCanon);
        if (direct != null && vn.getDef() == null) {
            return new BaseOffset(direct, 0L);
        }

        PcodeOp def = vn.getDef();
        if (def == null) {
            return direct != null ? new BaseOffset(direct, 0L) : null;
        }

        int op = def.getOpcode();
        if (op == PcodeOp.COPY || op == PcodeOp.CAST) {
            BaseOffset inner = resolveBaseOffset(def.getInput(0), origToCanon, seen);
            if (inner != null) {
                return inner;
            }
        } else if (op == PcodeOp.INT_ADD && def.getNumInputs() >= 2) {
            Varnode a = def.getInput(0);
            Varnode b = def.getInput(1);
            if (b.isConstant()) {
                BaseOffset inner = resolveBaseOffset(a, origToCanon, seen);
                if (inner != null) {
                    return new BaseOffset(inner.base, inner.offset + signedConstantOffset(b));
                }
            } else if (a.isConstant()) {
                BaseOffset inner = resolveBaseOffset(b, origToCanon, seen);
                if (inner != null) {
                    return new BaseOffset(inner.base, inner.offset + signedConstantOffset(a));
                }
            }
        } else if (op == PcodeOp.INT_SUB && def.getNumInputs() >= 2 && def.getInput(1).isConstant()) {
            BaseOffset inner = resolveBaseOffset(def.getInput(0), origToCanon, seen);
            if (inner != null) {
                return new BaseOffset(inner.base, inner.offset - signedConstantOffset(def.getInput(1)));
            }
        } else if (op == PcodeOp.PTRSUB && def.getNumInputs() >= 2 && def.getInput(1).isConstant()) {
            // Avoid treating stack spacebase pointer arithmetic as struct accesses.
            Varnode baseVn = def.getInput(0);
            if (baseVn.isRegister() && varnodeToCanon(baseVn, origToCanon) == null) {
                return null;
            }
            BaseOffset inner = resolveBaseOffset(baseVn, origToCanon, seen);
            if (inner != null) {
                return new BaseOffset(inner.base, inner.offset + signedConstantOffset(def.getInput(1)));
            }
        } else if (op == PcodeOp.PTRADD && def.getNumInputs() >= 3) {
            Varnode idx = def.getInput(1);
            Varnode elemSz = def.getInput(2);
            if (idx.isConstant() && elemSz.isConstant()) {
                BaseOffset inner = resolveBaseOffset(def.getInput(0), origToCanon, seen);
                if (inner != null) {
                    return new BaseOffset(
                        inner.base,
                        inner.offset + signedConstantOffset(idx) * signedConstantOffset(elemSz)
                    );
                }
            }
        }

        if (direct != null) {
            return new BaseOffset(direct, 0L);
        }
        return null;
    }

    private String resolveExactVar(Varnode vn, Map<String, String> origToCanon, Set<Varnode> seen) {
        if (vn == null || !seen.add(vn)) {
            return null;
        }
        String direct = varnodeToCanon(vn, origToCanon);
        if (direct != null) {
            return direct;
        }
        PcodeOp def = vn.getDef();
        if (def == null) {
            return null;
        }
        int op = def.getOpcode();
        if (op == PcodeOp.COPY || op == PcodeOp.CAST) {
            return resolveExactVar(def.getInput(0), origToCanon, seen);
        }
        if ((op == PcodeOp.INT_ADD || op == PcodeOp.PTRSUB)
            && def.getNumInputs() >= 2
            && def.getInput(1).isConstant()
            && def.getInput(1).getOffset() == 0L) {
            return resolveExactVar(def.getInput(0), origToCanon, seen);
        }
        return null;
    }

    private BaseOffset resolveLoadBaseOffset(Varnode vn, Map<String, String> origToCanon, Set<Varnode> seen) {
        if (vn == null || !seen.add(vn)) {
            return null;
        }
        PcodeOp def = vn.getDef();
        if (def == null) {
            return null;
        }
        int op = def.getOpcode();
        if (op == PcodeOp.COPY || op == PcodeOp.CAST) {
            return resolveLoadBaseOffset(def.getInput(0), origToCanon, seen);
        }
        if (op == PcodeOp.LOAD && def.getNumInputs() >= 2) {
            return resolveBaseOffset(def.getInput(1), origToCanon, new HashSet<>());
        }
        return null;
    }

    private static String varnodeToCanon(Varnode vn, Map<String, String> origToCanon) {
        HighVariable hv = vn.getHigh();
        if (hv == null) {
            return null;
        }
        if (hv.getSymbol() != null && hv.getSymbol().getName() != null) {
            String hit = origToCanon.get(hv.getSymbol().getName());
            if (hit != null) {
                return hit;
            }
        }
        if (hv.getName() != null) {
            return origToCanon.get(hv.getName());
        }
        return null;
    }

    private boolean isVtableDispatchTarget(Varnode targetVn, Set<Varnode> seen) {
        if (targetVn == null || !seen.add(targetVn)) {
            return false;
        }
        PcodeOp def = targetVn.getDef();
        if (def == null) {
            return false;
        }
        int op = def.getOpcode();
        if (op == PcodeOp.COPY || op == PcodeOp.CAST) {
            return isVtableDispatchTarget(def.getInput(0), seen);
        }
        if (op == PcodeOp.LOAD && def.getNumInputs() >= 2) {
            Varnode vtableSlotAddr = def.getInput(1);
            // Strip optional offset (+ slot) to see if vtable base itself came from LOAD(*(obj + 0)).
            Varnode vtablePtr = unwrapZeroOrSmallAdd(vtableSlotAddr);
            PcodeOp vptrLoad = vtablePtr != null ? vtablePtr.getDef() : null;
            while (vptrLoad != null && (vptrLoad.getOpcode() == PcodeOp.COPY || vptrLoad.getOpcode() == PcodeOp.CAST)) {
                vptrLoad = vptrLoad.getInput(0).getDef();
            }
            if (vptrLoad != null && vptrLoad.getOpcode() == PcodeOp.LOAD) {
                return true;
            }
        }
        return false;
    }

    private static Varnode unwrapZeroOrSmallAdd(Varnode vn) {
        PcodeOp def = vn != null ? vn.getDef() : null;
        if (def == null) {
            return vn;
        }
        int op = def.getOpcode();
        if (op == PcodeOp.COPY || op == PcodeOp.CAST) {
            return unwrapZeroOrSmallAdd(def.getInput(0));
        }
        if (op == PcodeOp.INT_ADD && def.getNumInputs() >= 2) {
            return def.getInput(0).isConstant() ? def.getInput(1) : def.getInput(0);
        }
        if ((op == PcodeOp.PTRSUB || op == PcodeOp.PTRADD) && def.getNumInputs() >= 2) {
            return def.getInput(0);
        }
        return vn;
    }

    private void maybeAddStringAtOffset(long offset, Set<String> out) {
        AddressSpace space = currentProgram.getAddressFactory().getDefaultAddressSpace();
        try {
            Address addr = space.getAddress(offset);
            maybeAddStringAtAddress(addr, out);
        } catch (Exception ignored) {
            // Invalid offset for address space.
        }
    }

    private void maybeAddStringAtAddress(Address addr, Set<String> out) {
        if (addr == null) {
            return;
        }
        Data d = currentProgram.getListing().getDataAt(addr);
        if (d == null) {
            d = currentProgram.getListing().getDataContaining(addr);
        }
        if (d != null && d.hasStringValue()) {
            Object val = d.getValue();
            if (val != null) {
                String s = val.toString().trim();
                if (!s.isEmpty() && s.length() <= 120) {
                    out.add(s);
                }
            }
        }
    }

    private static String canonicalizeC(String code, Map<String, String> origToCanon) {
        Map<String, String> typeNorm = Map.ofEntries(
            Map.entry("undefined8", "u64"),
            Map.entry("ulonglong", "u64"),
            Map.entry("ulong", "u64"),
            Map.entry("undefined4", "u32"),
            Map.entry("uint", "u32"),
            Map.entry("undefined2", "u16"),
            Map.entry("ushort", "u16"),
            Map.entry("undefined1", "u8"),
            Map.entry("undefined", "u8"),
            Map.entry("byte", "u8"),
            Map.entry("float", "f32"),
            Map.entry("double", "f64")
        );

        StringBuilder sb = new StringBuilder(code.length());
        int n = code.length();
        int i = 0;
        while (i < n) {
            char c = code.charAt(i);
            if (c == '"' || c == '\'') {
                char quote = c;
                int start = i++;
                while (i < n) {
                    char sc = code.charAt(i++);
                    if (sc == '\\' && i < n) {
                        i++;
                    } else if (sc == quote) {
                        break;
                    }
                }
                sb.append(code, start, i);
            } else if (c == '/' && i + 1 < n && code.charAt(i + 1) == '/') {
                int start = i;
                i += 2;
                while (i < n && code.charAt(i) != '\n') {
                    i++;
                }
                sb.append(code, start, i);
            } else if (c == '/' && i + 1 < n && code.charAt(i + 1) == '*') {
                int start = i;
                i += 2;
                while (i + 1 < n && !(code.charAt(i) == '*' && code.charAt(i + 1) == '/')) {
                    i++;
                }
                if (i + 1 < n) {
                    i += 2;
                } else {
                    i = n;
                }
                sb.append(code, start, i);
            } else if (Character.isLetter(c) || c == '_') {
                int start = i++;
                while (i < n && (Character.isLetterOrDigit(code.charAt(i)) || code.charAt(i) == '_')) {
                    i++;
                }
                String ident = code.substring(start, i);
                boolean prevAlnum = start > 0 && (Character.isLetterOrDigit(code.charAt(start - 1)) || code.charAt(start - 1) == '_');
                boolean isMemberAccess = (start > 0 && code.charAt(start - 1) == '.')
                    || (start > 1 && code.charAt(start - 2) == '-' && code.charAt(start - 1) == '>');
                if (!prevAlnum && !isMemberAccess && origToCanon.containsKey(ident)) {
                    sb.append(origToCanon.get(ident));
                } else if (!prevAlnum && !isMemberAccess && typeNorm.containsKey(ident)) {
                    sb.append(typeNorm.get(ident));
                } else {
                    sb.append(ident);
                }
            } else {
                sb.append(c);
                i++;
            }
        }
        return sb.toString().trim();
    }

    private static String normalizeDataTypeName(DataType dt, int size) {
        if (dt != null) {
            String low = dt.getName().toLowerCase();
            if (dt instanceof Pointer || low.contains("*")) {
                return "ptr";
            }
            if (low.contains("float")) {
                return "f32";
            }
            if (low.contains("double")) {
                return "f64";
            }
            if (low.contains("bool")) {
                return "bool";
            }
        }
        return switch (size) {
            case 1 -> "u8";
            case 2 -> "u16";
            case 4 -> "u32";
            case 8 -> "u64";
            case 16 -> "u128";
            default -> "u8";
        };
    }

    private static String normalizeCStyleType(String raw) {
        String s = raw.trim().replaceAll("\\s+", " ").toLowerCase();
        if (s.equals("f32") || s.equals("float")) {
            return "f32";
        }
        if (s.equals("f64") || s.equals("double")) {
            return "f64";
        }
        if (s.contains("*")) {
            return "ptr";
        }
        if (s.equals("u8") || s.equals("char") || s.equals("bool") || s.equals("uint8_t")
            || s.equals("int8_t") || s.equals("unsigned char") || s.equals("signed char") || s.equals("byte")) {
            return "u8";
        }
        if (s.equals("u16") || s.equals("short") || s.equals("ushort") || s.equals("uint16_t")
            || s.equals("int16_t") || s.equals("unsigned short") || s.equals("signed short")) {
            return "u16";
        }
        if (s.equals("u32") || s.equals("int") || s.equals("uint") || s.equals("uint32_t")
            || s.equals("int32_t") || s.equals("unsigned int") || s.equals("signed int")) {
            return "u32";
        }
        if (s.equals("u64") || s.equals("long") || s.equals("longlong") || s.equals("ulonglong")
            || s.equals("long long") || s.equals("unsigned long long") || s.equals("uint64_t")
            || s.equals("int64_t")) {
            return "u64";
        }
        return s;
    }

    private static int inferSizeFromCanonicalType(String ty, int ptrBytes) {
        return switch (ty) {
            case "u8", "bool", "char" -> 1;
            case "u16" -> 2;
            case "u32", "f32" -> 4;
            case "u64", "f64" -> 8;
            case "u128" -> 16;
            case "ptr" -> ptrBytes;
            default -> 4;
        };
    }

    private static JsonArray toJsonArray(Iterable<String> items) {
        JsonArray arr = new JsonArray();
        for (String item : items) {
            arr.add(item);
        }
        return arr;
    }
}
