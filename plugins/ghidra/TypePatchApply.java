// Non-destructively apply stitched TypePatch structs, parameter/local types, and names in Ghidra.
//@category TypePatch

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.decompiler.DecompiledFunction;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.data.ArrayDataType;
import ghidra.program.model.data.BooleanDataType;
import ghidra.program.model.data.ByteDataType;
import ghidra.program.model.data.CategoryPath;
import ghidra.program.model.data.CharDataType;
import ghidra.program.model.data.DataType;
import ghidra.program.model.data.DataTypeConflictHandler;
import ghidra.program.model.data.DataTypeManager;
import ghidra.program.model.data.DoubleDataType;
import ghidra.program.model.data.Pointer;
import ghidra.program.model.data.PointerDataType;
import ghidra.program.model.data.FloatDataType;
import ghidra.program.model.data.IntegerDataType;
import ghidra.program.model.data.LongLongDataType;
import ghidra.program.model.data.PointerDataType;
import ghidra.program.model.data.ShortDataType;
import ghidra.program.model.data.SignedByteDataType;
import ghidra.program.model.data.Structure;
import ghidra.program.model.data.StructureDataType;
import ghidra.program.model.data.UnsignedIntegerDataType;
import ghidra.program.model.data.UnsignedLongLongDataType;
import ghidra.program.model.data.UnsignedShortDataType;
import ghidra.program.model.data.VoidDataType;
import ghidra.program.model.listing.CommentType;
import ghidra.program.model.listing.Function;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.pcode.HighFunction;
import ghidra.program.model.pcode.HighFunctionDBUtil;
import ghidra.program.model.pcode.HighSymbol;
import ghidra.program.model.pcode.LocalSymbolMap;
import ghidra.program.model.symbol.SourceType;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.io.FileReader;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class TypePatchApply extends GhidraScript {

    private static final CategoryPath TYPEPATCH_CAT = new CategoryPath("/TypePatch");

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 1) {
            throw new IllegalArgumentException(
                "Usage: TypePatchApply <plan_json_path> [after_json_path] "
                + "[--min-confidence <float>] [--tau-apply <float>] [--tau-comment <float>] "
                + "[--force-go] [--rust-comment-only | --no-rust-comment-only]"
            );
        }

        String planPath = args[0];
        String afterPath = null;
        double minConfidence = 0.0;
        double tauApply = -1.0;
        double tauComment = 0.35;
        boolean forceGo = false;
        boolean rustCommentOnly = true;
        boolean explicitRustFlag = false;

        for (int i = 1; i < args.length; i++) {
            if ("--min-confidence".equals(args[i]) && i + 1 < args.length) {
                minConfidence = Double.parseDouble(args[++i]);
            } else if ("--tau-apply".equals(args[i]) && i + 1 < args.length) {
                tauApply = Double.parseDouble(args[++i]);
            } else if ("--tau-comment".equals(args[i]) && i + 1 < args.length) {
                tauComment = Double.parseDouble(args[++i]);
            } else if ("--force-go".equals(args[i])) {
                forceGo = true;
            } else if ("--rust-comment-only".equals(args[i])) {
                rustCommentOnly = true;
                explicitRustFlag = true;
            } else if ("--no-rust-comment-only".equals(args[i])) {
                rustCommentOnly = false;
                explicitRustFlag = true;
            } else if (!args[i].startsWith("--") && afterPath == null) {
                afterPath = args[i];
            }
        }
        if (tauApply < 0.0) {
            tauApply = minConfidence;
        }
        if (!forceGo && isGoProgram()) {
            throw new IllegalStateException(
                "Unsupported Go binary detected (.gopclntab/.go.buildinfo). "
                + "Pass --force-go to override."
            );
        }

        JsonObject plan;
        try (FileReader fr = new FileReader(planPath, StandardCharsets.UTF_8)) {
            plan = JsonParser.parseReader(fr).getAsJsonObject();
        }
        boolean diagRust = false;
        if (plan.has("diagnostics") && plan.get("diagnostics").isJsonObject()) {
            JsonObject diag = plan.getAsJsonObject("diagnostics");
            if (diag.has("is_rust") && diag.get("is_rust").getAsBoolean()) {
                diagRust = true;
            }
            if (!explicitRustFlag && diag.has("rust_comment_only")) {
                rustCommentOnly = diag.get("rust_comment_only").getAsBoolean();
            }
        }
        boolean applyRustCommentsOnly = rustCommentOnly && (diagRust || isRustProgram());

        DataTypeManager dtm = currentProgram.getDataTypeManager();
        int ptrSize = currentProgram.getDefaultPointerSize();
        String fmt = currentProgram.getExecutableFormat();
        boolean isMsvc = fmt != null && fmt.toLowerCase().contains("pe");
        int longSize = (ptrSize == 8 && !isMsvc) ? 8 : 4;

        int appliedStructs = 0;
        int appliedFunctions = 0;
        int appliedVars = 0;
        int commentedFunctions = 0;
        int commentedVars = 0;
        List<String> errors = new ArrayList<>();

        JsonArray structsArr = plan.has("structs") ? plan.getAsJsonArray("structs") : new JsonArray();

        // Pass 1: Forward-declare all stitched structs in /TypePatch.
        int txId = currentProgram.startTransaction("TypePatch Apply");
        boolean committed = false;
        try {
            if (!applyRustCommentsOnly) {
                for (JsonElement el : structsArr) {
                    JsonObject stObj = el.getAsJsonObject();
                    String stName = stObj.get("name").getAsString();
                    int rawSize = stObj.has("size") ? stObj.get("size").getAsInt() : ptrSize;
                    int stSize = Math.min(0x100000, Math.max(1, rawSize));
                    StructureDataType sdt = new StructureDataType(TYPEPATCH_CAT, stName, stSize, dtm);
                    dtm.addDataType(sdt, DataTypeConflictHandler.REPLACE_HANDLER);
                }

                // Pass 2: Populate struct fields now that all structs exist for mutual/recursive pointers.
                for (JsonElement el : structsArr) {
                    JsonObject stObj = el.getAsJsonObject();
                    String stName = stObj.get("name").getAsString();
                    DataType existing = dtm.getDataType(TYPEPATCH_CAT, stName);
                    if (!(existing instanceof Structure struct)) {
                        errors.add("Could not resolve forward-declared struct: " + stName);
                        continue;
                    }

                    JsonArray fieldsArr = stObj.has("fields") ? stObj.getAsJsonArray("fields") : new JsonArray();
                    for (JsonElement fel : fieldsArr) {
                        JsonObject fObj = fel.getAsJsonObject();
                        String offHex = fObj.get("off").getAsString();
                        long offLong = parseOffsetSafe(offHex);
                        if (offLong < 0L) {
                            errors.add(stName + "+" + offHex + ": out-of-range offset skipped");
                            continue;
                        }
                        int off = (int) offLong;
                        int sz = Math.max(1, fObj.get("sz").getAsInt());
                        String kind = fObj.has("kind") ? fObj.get("kind").getAsString() : "data";
                        String ty = fObj.get("ty").getAsString();
                        String ptrTo = (fObj.has("ptr_to") && !fObj.get("ptr_to").isJsonNull())
                            ? fObj.get("ptr_to").getAsString()
                            : null;
                        int arr = fObj.has("arr") ? Math.max(1, fObj.get("arr").getAsInt()) : 1;

                        try {
                            DataType elemDt = resolveFieldDataType(dtm, kind, ty, ptrTo, sz, ptrSize, longSize);
                            DataType fieldDt = arr > 1
                                ? new ArrayDataType(elemDt, arr, Math.max(1, elemDt.getLength()), dtm)
                                : elemDt;

                            long neededLen = (long) off + Math.max(1, fieldDt.getLength());
                            if (neededLen > 0x100000L || neededLen > Integer.MAX_VALUE) {
                                errors.add(stName + "+" + offHex + ": field span exceeds max struct bounds");
                                continue;
                            }
                            if ((int) neededLen > struct.getLength()) {
                                struct.growStructure((int) neededLen - struct.getLength());
                            }

                            String fieldName = "field_" + offHex;
                            struct.replaceAtOffset(off, fieldDt, fieldDt.getLength(), fieldName, "TypePatch");
                        } catch (Exception ex) {
                            errors.add(stName + "+" + offHex + ": " + ex.getMessage());
                        }
                    }
                    appliedStructs++;
                }
            }

            // Pass 3: Apply parameter/local types and conservative names per function.
            JsonObject funcsObj = plan.has("functions") ? plan.getAsJsonObject("functions") : new JsonObject();
            List<Function> patchedFuncs = new ArrayList<>();

            DecompInterface decomp = new DecompInterface();
            setupDecompiler(decomp);
            try {
                for (Map.Entry<String, JsonElement> entry : funcsObj.entrySet()) {
                    if (monitor.isCancelled()) {
                        break;
                    }
                    String addrStr = entry.getKey();
                    JsonObject rec = entry.getValue().getAsJsonObject();
                    if (rec.has("validation_errors") && rec.get("validation_errors").isJsonArray()
                        && rec.getAsJsonArray("validation_errors").size() > 0) {
                        continue;
                    }
                    double conf = rec.has("confidence") ? rec.get("confidence").getAsDouble() : 1.0;
                    if (conf < tauApply && conf < tauComment) {
                        continue;
                    }

                    Address addr;
                    try {
                        addr = toAddr(addrStr);
                    } catch (Exception ex) {
                        errors.add("Invalid address " + addrStr);
                        continue;
                    }
                    Function func = currentProgram.getFunctionManager().getFunctionAt(addr);
                    if (func == null) {
                        errors.add("Function not found at " + addrStr);
                        continue;
                    }

                    JsonObject patch = rec.getAsJsonObject("patch");
                    if (applyRustCommentsOnly) {
                        String rustNote = buildRustAnnotationComment(patch, conf);
                        if (!rustNote.isEmpty()) {
                            String prevEol = currentProgram.getListing().getComment(CommentType.EOL, addr);
                            if (prevEol == null || !prevEol.contains("[TypePatch Rust")) {
                                currentProgram.getListing().setComment(
                                    addr,
                                    CommentType.EOL,
                                    (prevEol == null || prevEol.isBlank()) ? rustNote : (prevEol + " | " + rustNote)
                                );
                            }
                            commentedFunctions++;
                            commentedVars += countPatchFieldsAndVars(patch);
                        }
                        patchedFuncs.add(func);
                        continue;
                    }
                    if (conf < tauApply) {
                        // Medium confidence tier [tau_comment, tau_apply): plate comment only.
                        String note = buildMediumConfidenceComment(patch, conf);
                        String existingComment = func.getComment();
                        if (existingComment == null || !existingComment.contains("[TypePatch")) {
                            func.setComment(
                                (existingComment == null || existingComment.isBlank())
                                    ? note
                                    : (existingComment + "\n\n" + note)
                            );
                            commentedFunctions++;
                            commentedVars += countPatchFieldsAndVars(patch);
                        }
                        continue;
                    }
                    Map<String, String> varMap = new HashMap<>();
                    if (rec.has("var_map") && rec.get("var_map").isJsonObject()) {
                        for (Map.Entry<String, JsonElement> ve : rec.getAsJsonObject("var_map").entrySet()) {
                            varMap.put(ve.getKey(), ve.getValue().getAsString());
                        }
                    }

                    // Build name lookup: canonical id -> conservative semantic name (skip "unknown").
                    Map<String, String> nameOverrides = new HashMap<>();
                    Map<String, String> fieldNames = new HashMap<>();
                    if (patch.has("names") && patch.get("names").isJsonArray()) {
                        for (JsonElement ne : patch.getAsJsonArray("names")) {
                            JsonObject no = ne.getAsJsonObject();
                            String nid = no.get("id").getAsString();
                            String nname = no.get("name").getAsString().trim();
                            if (!isConservativeSkipName(nname)) {
                                if (nid.startsWith("0x")) {
                                    fieldNames.put(nid, nname);
                                } else {
                                    nameOverrides.put(nid, nname);
                                }
                            }
                        }
                    }

                    // Apply semantic field names only when unambiguously owned by a single struct at that offset.
                    if (!fieldNames.isEmpty() && patch.has("structs") && patch.get("structs").isJsonArray()) {
                        Map<String, List<String>> offToStructNames = new HashMap<>();
                        for (JsonElement se : patch.getAsJsonArray("structs")) {
                            JsonObject so = se.getAsJsonObject();
                            String stName = so.get("name").getAsString();
                            if (so.has("fields") && so.get("fields").isJsonArray()) {
                                for (JsonElement fe : so.getAsJsonArray("fields")) {
                                    String fOff = fe.getAsJsonObject().get("off").getAsString().toLowerCase();
                                    offToStructNames.computeIfAbsent(fOff, k -> new ArrayList<>()).add(stName);
                                }
                            }
                        }
                        for (Map.Entry<String, String> fne : fieldNames.entrySet()) {
                            List<String> owners = offToStructNames.get(fne.getKey().toLowerCase());
                            if (owners == null || owners.size() != 1) {
                                continue;
                            }
                            DataType stDt = dtm.getDataType(TYPEPATCH_CAT, owners.get(0));
                            if (stDt instanceof Structure struct) {
                                long offLong = parseOffsetSafe(fne.getKey());
                                if (offLong < 0L) {
                                    continue;
                                }
                                try {
                                    int off = (int) offLong;
                                    var comp = struct.getComponentAt(off);
                                    if (comp != null && comp.getOffset() == off) {
                                        String cur = comp.getFieldName();
                                        if (cur == null || cur.startsWith("field_")) {
                                            comp.setFieldName(fne.getValue());
                                        }
                                    }
                                } catch (Exception ignored) {
                                    // Ignore field rename collision/offset mismatch.
                                }
                            }
                        }
                    }

                    DecompileResults dr = decomp.decompileFunction(func, 30, monitor);
                    if (dr == null || !dr.decompileCompleted() || dr.getHighFunction() == null) {
                        errors.add("Decompile failed before patch at " + addrStr);
                        continue;
                    }
                    HighFunction hf = dr.getHighFunction();
                    LocalSymbolMap lsm = hf.getLocalSymbolMap();
                    Map<String, HighSymbol> origSymByName = new HashMap<>();
                    Iterator<HighSymbol> sit = lsm.getSymbols();
                    while (sit.hasNext()) {
                        HighSymbol hs = sit.next();
                        if (hs != null && hs.getName() != null) {
                            origSymByName.put(hs.getName(), hs);
                        }
                    }

                    boolean userDefinedSig = func.getSignatureSource() == SourceType.USER_DEFINED;
                    // Ensure DB parameters exist before updating parameter types.
                    if (func.getParameterCount() < lsm.getNumParams()) {
                        try {
                            HighFunctionDBUtil.commitParamsToDatabase(
                                hf,
                                false,
                                HighFunctionDBUtil.ReturnCommitOption.NO_COMMIT,
                                SourceType.ANALYSIS
                            );
                        } catch (Exception ex) {
                            errors.add("commitParams failed at " + addrStr + ": " + ex.getMessage());
                        }
                    }

                    JsonObject sig = patch.getAsJsonObject("sig");
                    boolean funcTouched = false;
                    if (sig != null && sig.has("params") && sig.get("params").isJsonArray()) {
                        for (JsonElement pe : sig.getAsJsonArray("params")) {
                            JsonObject po = pe.getAsJsonObject();
                            String cid = po.get("id").getAsString();
                            String cty = po.get("ty").getAsString();
                            HighSymbol hs = findHighSymbol(cid, varMap, lsm, origSymByName);
                            if (hs == null) {
                                continue;
                            }
                            DataType dt = resolveCType(dtm, cty, ptrSize, longSize);
                            String newName = nameOverrides.get(cid);
                            if (dt == null && newName == null) {
                                continue;
                            }
                            if (applyHighSymbolUpdate(hs, newName, dt, addrStr, cid, errors)) {
                                appliedVars++;
                                funcTouched = true;
                            }
                        }
                    }

                    if (patch.has("locals") && patch.get("locals").isJsonArray()) {
                        for (JsonElement le : patch.getAsJsonArray("locals")) {
                            JsonObject lo = le.getAsJsonObject();
                            String cid = lo.get("id").getAsString();
                            String cty = lo.get("ty").getAsString();
                            HighSymbol hs = findHighSymbol(cid, varMap, lsm, origSymByName);
                            if (hs == null) {
                                continue;
                            }
                            DataType dt = resolveCType(dtm, cty, ptrSize, longSize);
                            String newName = nameOverrides.get(cid);
                            if (dt == null && newName == null) {
                                continue;
                            }
                            if (applyHighSymbolUpdate(hs, newName, dt, addrStr, cid, errors)) {
                                appliedVars++;
                                funcTouched = true;
                            }
                        }
                    }

                    if (!userDefinedSig && sig != null && sig.has("cc") && !sig.get("cc").isJsonNull()) {
                        String cc = sig.get("cc").getAsString().trim();
                        if (!cc.isEmpty() && currentProgram.getCompilerSpec().getCallingConvention(cc) != null) {
                            try {
                                func.setCallingConvention(cc);
                                funcTouched = true;
                            } catch (Exception ignored) {
                            }
                        }
                    }

                    boolean hasStructs = patch.has("structs") && patch.get("structs").isJsonArray()
                        && patch.getAsJsonArray("structs").size() > 0;
                    if (!userDefinedSig && sig != null && sig.has("ret")) {
                        DataType retDt = resolveCType(dtm, sig.get("ret").getAsString(), ptrSize, longSize);
                        boolean bothVoid = (retDt instanceof VoidDataType)
                            && (func.getReturnType() instanceof VoidDataType);
                        boolean isNonVoid = retDt != null && !(retDt instanceof VoidDataType);
                        if (retDt != null && !bothVoid && (funcTouched || hasStructs || isNonVoid)) {
                            try {
                                func.setReturnType(retDt, SourceType.USER_DEFINED);
                                funcTouched = true;
                            } catch (Exception ignored) {
                                // Some auto/void signatures reject explicit updates cleanly.
                            }
                        }
                    }

                    String fnNewName = nameOverrides.get("fn");
                    boolean userDefinedFn = func.getSymbol().getSource() == SourceType.USER_DEFINED;
                    if (!userDefinedFn && fnNewName != null && isDefaultFunctionName(func.getName())) {
                        try {
                            func.setName(fnNewName, SourceType.USER_DEFINED);
                            funcTouched = true;
                        } catch (Exception ex) {
                            errors.add("Rename fn at " + addrStr + ": " + ex.getMessage());
                        }
                    }

                    if (funcTouched) {
                        appliedFunctions++;
                    }
                    patchedFuncs.add(func);
                }
            } finally {
                decomp.dispose();
            }

            committed = !monitor.isCancelled();

            // Pass 4: Re-decompile with a fresh DecompInterface so updated structs/types materialize in C output.
            if (afterPath != null) {
                JsonObject afterC = new JsonObject();
                DecompInterface freshDecomp = new DecompInterface();
                setupDecompiler(freshDecomp);
                try {
                    for (Function func : patchedFuncs) {
                        if (monitor.isCancelled()) {
                            break;
                        }
                        DecompileResults dr = freshDecomp.decompileFunction(func, 30, monitor);
                        if (dr != null && dr.decompileCompleted() && dr.getDecompiledFunction() != null) {
                            afterC.addProperty(hexAddr(func.getEntryPoint()), dr.getDecompiledFunction().getC().trim());
                        }
                    }
                } finally {
                    freshDecomp.dispose();
                }

                JsonObject stats = new JsonObject();
                stats.addProperty("applied_structs", appliedStructs);
                stats.addProperty("applied_functions", appliedFunctions);
                stats.addProperty("applied_vars", appliedVars);
                stats.addProperty("commented_functions", commentedFunctions);
                stats.addProperty("commented_vars", commentedVars);
                stats.addProperty("rust_comment_only", applyRustCommentsOnly);
                JsonArray errArr = new JsonArray();
                for (String err : errors) {
                    errArr.add(err);
                }
                stats.add("errors", errArr);

                JsonObject afterRoot = new JsonObject();
                afterRoot.add("stats", stats);
                afterRoot.add("after_c", afterC);

                Gson gson = new GsonBuilder().setPrettyPrinting().disableHtmlEscaping().create();
                try (FileWriter fw = new FileWriter(afterPath, StandardCharsets.UTF_8)) {
                    gson.toJson(afterRoot, fw);
                }
            }
        } finally {
            currentProgram.endTransaction(txId, committed);
        }

        println(
            "TypePatchApply complete: structs=" + appliedStructs
            + ", functions=" + appliedFunctions
            + ", vars=" + appliedVars
            + ", errors=" + errors.size()
        );
    }

    private void setupDecompiler(DecompInterface decomp) {
        DecompileOptions opts = new DecompileOptions();
        decomp.setOptions(opts);
        decomp.toggleCCode(true);
        decomp.toggleSyntaxTree(true);
        decomp.setSimplificationStyle("decompile");
        if (!decomp.openProgram(currentProgram)) {
            throw new RuntimeException("Failed to open program in DecompInterface: " + decomp.getLastMessage());
        }
    }

    private static HighSymbol findHighSymbol(
        String canonId,
        Map<String, String> varMap,
        LocalSymbolMap lsm,
        Map<String, HighSymbol> origSymByName
    ) {
        String orig = varMap.get(canonId);
        if (orig != null && origSymByName.containsKey(orig)) {
            return origSymByName.get(orig);
        }
        if (canonId.startsWith("p")) {
            try {
                int slot = Integer.parseInt(canonId.substring(1));
                if (slot >= 0 && slot < lsm.getNumParams()) {
                    return lsm.getParamSymbol(slot);
                }
            } catch (NumberFormatException ignored) {
                // Fall through.
            }
        }
        return null;
    }

    private static boolean isAutoParamError(Exception ex) {
        String msg = ex.getMessage();
        return msg != null && msg.toLowerCase().contains("auto-parameter");
    }

    private static boolean applyHighSymbolUpdate(
        HighSymbol hs,
        String newName,
        DataType dt,
        String addrStr,
        String cid,
        List<String> errors
    ) {
        if (hs.getSymbol() != null && hs.getSymbol().getSource() == SourceType.USER_DEFINED) {
            // Respect explicit analyst annotations rather than overwriting USER_DEFINED symbols.
            return false;
        }
        boolean isThisAuto = "this".equals(hs.getName());
        String effectiveName = isThisAuto ? null : newName;
        try {
            HighFunctionDBUtil.updateDBVariable(hs, effectiveName, dt, SourceType.USER_DEFINED);
            return true;
        } catch (Exception ex) {
            if (isAutoParamError(ex) || isThisAuto) {
                if (effectiveName != null && dt != null) {
                    try {
                        HighFunctionDBUtil.updateDBVariable(hs, null, dt, SourceType.USER_DEFINED);
                        return true;
                    } catch (Exception ex2) {
                        if (isAutoParamError(ex2) || isThisAuto) {
                            return false;
                        }
                        errors.add(addrStr + ":" + cid + ": " + ex2.getMessage());
                        return false;
                    }
                }
                return false;
            }
            if (effectiveName != null && dt != null) {
                // Retry type-only update if rename caused a DuplicateNameException.
                try {
                    HighFunctionDBUtil.updateDBVariable(hs, null, dt, SourceType.USER_DEFINED);
                    return true;
                } catch (Exception ex2) {
                    if (isAutoParamError(ex2)) {
                        return false;
                    }
                    errors.add(addrStr + ":" + cid + ": " + ex2.getMessage());
                    return false;
                }
            }
            errors.add(addrStr + ":" + cid + ": " + ex.getMessage());
            return false;
        }
    }

    private static DataType resolveFieldDataType(
        DataTypeManager dtm,
        String kind,
        String ty,
        String ptrTo,
        int size,
        int ptrSize,
        int longSize
    ) {
        if ("vtbl".equals(kind)) {
            DataType voidPtr = new PointerDataType(VoidDataType.dataType, ptrSize, dtm);
            return new PointerDataType(voidPtr, ptrSize, dtm);
        }
        if ("ptr".equals(kind) && ptrTo != null && !ptrTo.isEmpty()) {
            DataType target = dtm.getDataType(TYPEPATCH_CAT, ptrTo);
            if (target != null) {
                int depth = 0;
                if (ty != null) {
                    for (int i = 0; i < ty.length(); i++) {
                        if (ty.charAt(i) == '*') {
                            depth++;
                        }
                    }
                }
                DataType cur = target;
                for (int i = 0; i < Math.max(1, depth); i++) {
                    cur = new PointerDataType(cur, ptrSize, dtm);
                }
                return cur;
            }
            DataType fallbackPtr = resolveCType(dtm, ty, ptrSize, longSize);
            if (fallbackPtr instanceof Pointer) {
                return fallbackPtr;
            }
            return new PointerDataType(VoidDataType.dataType, ptrSize, dtm);
        }
        DataType dt = resolveCType(dtm, ty, ptrSize, longSize);
        if (dt == null || dt instanceof VoidDataType || dt.getLength() <= 0) {
            return defaultScalarForSize(size, dtm);
        }
        return dt;
    }

    private static DataType resolveCType(DataTypeManager dtm, String rawType, int ptrSize, int longSize) {
        if (rawType == null) {
            return null;
        }
        String s = rawType.trim().replaceAll("\\s+", " ");
        if (s.isEmpty()) {
            return null;
        }
        if (s.matches(".*\\(\\*[^)]*\\).*")) {
            return new PointerDataType(VoidDataType.dataType, ptrSize, dtm);
        }
        int arrLen = 1;
        if (s.endsWith("]") && s.contains("[")) {
            int lb = s.lastIndexOf('[');
            String inside = s.substring(lb + 1, s.length() - 1).trim();
            try {
                int parsed = Integer.parseInt(inside);
                if (parsed > 1 && parsed <= 4096) {
                    arrLen = parsed;
                }
            } catch (NumberFormatException ignored) {
            }
            s = s.substring(0, lb).trim();
        }

        int ptrDepth = 0;
        while (true) {
            if (s.endsWith(" const")) {
                s = s.substring(0, s.length() - 6).trim();
                continue;
            }
            if (s.endsWith(" volatile")) {
                s = s.substring(0, s.length() - 9).trim();
                continue;
            }
            if (s.endsWith(" restrict")) {
                s = s.substring(0, s.length() - 9).trim();
                continue;
            }
            if (s.endsWith("*")) {
                ptrDepth++;
                s = s.substring(0, s.length() - 1).trim();
                continue;
            }
            break;
        }
        boolean stripped = true;
        while (stripped) {
            stripped = false;
            for (String kw : new String[] { "const ", "volatile ", "restrict ", "struct ", "class ", "union ", "enum " }) {
                if (s.startsWith(kw)) {
                    s = s.substring(kw.length()).trim();
                    stripped = true;
                }
            }
        }

        DataType stitched = dtm.getDataType(TYPEPATCH_CAT, s);
        DataType cur;
        if (stitched != null) {
            cur = stitched;
        } else {
            DataType prim = mapPrimitiveType(s, ptrSize, longSize);
            if (prim == null && ptrDepth > 0) {
                prim = VoidDataType.dataType;
            }
            if (prim == null) {
                return null;
            }
            cur = prim.clone(dtm);
        }
        for (int i = 0; i < ptrDepth; i++) {
            cur = new PointerDataType(cur, ptrSize, dtm);
        }
        if (arrLen > 1 && cur.getLength() > 0) {
            cur = new ArrayDataType(cur, arrLen, cur.getLength(), dtm);
        }
        return cur;
    }

    private static DataType mapPrimitiveType(String s, int ptrSize, int longSize) {
        String low = s.toLowerCase();
        return switch (low) {
            case "void" -> VoidDataType.dataType;
            case "bool", "_bool" -> BooleanDataType.dataType;
            case "char" -> CharDataType.dataType;
            case "float", "f32" -> FloatDataType.dataType;
            case "double", "f64" -> DoubleDataType.dataType;
            case "int8_t", "i8", "signed char" -> SignedByteDataType.dataType;
            case "uint8_t", "u8", "unsigned char", "byte" -> ByteDataType.dataType;
            case "int16_t", "i16", "short", "short int", "signed short" -> ShortDataType.dataType;
            case "uint16_t", "u16", "unsigned short", "ushort" -> UnsignedShortDataType.dataType;
            case "int32_t", "i32", "int", "signed int" -> IntegerDataType.dataType;
            case "uint32_t", "u32", "unsigned int", "uint", "unsigned" -> UnsignedIntegerDataType.dataType;
            case "int64_t", "i64", "long long", "signed long long", "longlong" -> LongLongDataType.dataType;
            case "uint64_t", "u64", "unsigned long long", "ulonglong" -> UnsignedLongLongDataType.dataType;
            case "long", "long int", "signed long" ->
                longSize == 8 ? LongLongDataType.dataType : IntegerDataType.dataType;
            case "unsigned long", "ulong" ->
                longSize == 8 ? UnsignedLongLongDataType.dataType : UnsignedIntegerDataType.dataType;
            case "size_t", "uintptr_t" ->
                ptrSize == 8 ? UnsignedLongLongDataType.dataType : UnsignedIntegerDataType.dataType;
            case "ssize_t", "intptr_t", "ptrdiff_t" ->
                ptrSize == 8 ? LongLongDataType.dataType : IntegerDataType.dataType;
            default -> null;
        };
    }

    private static DataType defaultScalarForSize(int size, DataTypeManager dtm) {
        return switch (size) {
            case 1 -> ByteDataType.dataType.clone(dtm);
            case 2 -> UnsignedShortDataType.dataType.clone(dtm);
            case 4 -> UnsignedIntegerDataType.dataType.clone(dtm);
            case 8 -> UnsignedLongLongDataType.dataType.clone(dtm);
            default -> new ArrayDataType(ByteDataType.dataType.clone(dtm), Math.max(1, size), 1, dtm);
        };
    }

    private static long parseOffsetSafe(String rawOff) {
        if (rawOff == null) {
            return -1L;
        }
        String s = rawOff.trim();
        if (s.isEmpty()) {
            return -1L;
        }
        long val;
        try {
            if (s.startsWith("0x") || s.startsWith("0X")) {
                val = Long.parseUnsignedLong(s.substring(2), 16);
            } else {
                val = Long.parseLong(s, 10);
            }
        } catch (NumberFormatException ex) {
            return -1L;
        }
        if (Long.compareUnsigned(val, 0x100000L) > 0) {
            return -1L;
        }
        return val;
    }

    private static boolean isConservativeSkipName(String name) {
        if (name.isEmpty()) {
            return true;
        }
        String low = name.toLowerCase();
        return low.equals("unknown") || low.equals("none") || low.equals("null")
            || low.startsWith("autostruct_") || low.startsWith("fun_") || low.startsWith("fn_");
    }

    private static boolean isDefaultFunctionName(String cur) {
        return cur.startsWith("FUN_") || cur.startsWith("fn_") || cur.startsWith("sub_");
    }

    private boolean isGoProgram() {
        for (MemoryBlock block : currentProgram.getMemory().getBlocks()) {
            String bn = block.getName().toLowerCase();
            if (bn.contains("gopclntab") || bn.contains("go.buildinfo")) {
                return true;
            }
        }
        return false;
    }

    private boolean isRustProgram() {
        for (MemoryBlock block : currentProgram.getMemory().getBlocks()) {
            String bn = block.getName().toLowerCase();
            if (bn.contains("rustc")) {
                return true;
            }
        }
        var symTable = currentProgram.getSymbolTable();
        for (String marker : new String[] {
            "rust_eh_personality", "_rust_eh_personality",
            "rust_begin_unwind", "_rust_begin_unwind",
            "__rust_alloc", "___rust_alloc"
        }) {
            if (symTable.getSymbols(marker).hasNext()) {
                return true;
            }
        }
        SymbolIterator it = symTable.getAllSymbols(true);
        int checked = 0;
        while (it.hasNext() && checked < 20000) {
            Symbol sym = it.next();
            checked++;
            String nm = sym.getName();
            if (nm != null && (nm.contains("rust_eh_personality") || nm.contains("rust_begin_unwind")
                || nm.contains("__rust_alloc"))) {
                return true;
            }
        }
        return false;
    }

    private static int countPatchFieldsAndVars(JsonObject patch) {
        int n = 0;
        if (patch.has("structs") && patch.get("structs").isJsonArray()) {
            for (JsonElement se : patch.getAsJsonArray("structs")) {
                JsonObject so = se.getAsJsonObject();
                if (so.has("fields") && so.get("fields").isJsonArray()) {
                    n += so.getAsJsonArray("fields").size();
                }
            }
        }
        if (patch.has("sig") && patch.get("sig").isJsonObject()) {
            JsonObject sig = patch.getAsJsonObject("sig");
            if (sig.has("params") && sig.get("params").isJsonArray()) {
                n += sig.getAsJsonArray("params").size();
            }
        }
        if (patch.has("locals") && patch.get("locals").isJsonArray()) {
            n += patch.getAsJsonArray("locals").size();
        }
        return n;
    }

    private static String buildRustAnnotationComment(JsonObject patch, double conf) {
        List<String> parts = new ArrayList<>();
        if (patch.has("structs") && patch.get("structs").isJsonArray()) {
            for (JsonElement se : patch.getAsJsonArray("structs")) {
                JsonObject so = se.getAsJsonObject();
                String sname = so.has("name") ? so.get("name").getAsString() : "RustStruct";
                if (so.has("fields") && so.get("fields").isJsonArray()) {
                    for (JsonElement fe : so.getAsJsonArray("fields")) {
                        JsonObject fo = fe.getAsJsonObject();
                        String off = fo.has("off") ? fo.get("off").getAsString() : "?";
                        String ty = fo.has("ty") ? fo.get("ty").getAsString() : "?";
                        parts.add(sname + "+" + off + ":" + ty);
                    }
                }
            }
        }
        if (patch.has("sig") && patch.get("sig").isJsonObject()) {
            JsonObject sig = patch.getAsJsonObject("sig");
            if (sig.has("params") && sig.get("params").isJsonArray()) {
                for (JsonElement pe : sig.getAsJsonArray("params")) {
                    JsonObject po = pe.getAsJsonObject();
                    parts.add(po.get("id").getAsString() + ":" + po.get("ty").getAsString());
                }
            }
        }
        if (parts.isEmpty()) {
            return "";
        }
        return String.format("[TypePatch Rust conf=%.2f] %s", conf, String.join(", ", parts));
    }

    private static String buildMediumConfidenceComment(JsonObject patch, double conf) {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("[TypePatch Suggestion conf=%.3f]", conf));
        if (patch.has("sig") && patch.get("sig").isJsonObject()) {
            JsonObject sig = patch.getAsJsonObject("sig");
            sb.append(" ret=").append(sig.has("ret") ? sig.get("ret").getAsString() : "?");
        }
        if (patch.has("structs") && patch.get("structs").isJsonArray()) {
            JsonArray arr = patch.getAsJsonArray("structs");
            if (arr.size() > 0) {
                sb.append(" structs=[");
                for (int i = 0; i < arr.size(); i++) {
                    if (i > 0) {
                        sb.append(", ");
                    }
                    sb.append(arr.get(i).getAsJsonObject().get("name").getAsString());
                }
                sb.append("]");
            }
        }
        return sb.toString();
    }

    private static String hexAddr(Address addr) {
        return "0x" + Long.toHexString(addr.getOffset());
    }
}
