package typepatch;

import com.google.gson.JsonObject;

import docking.ActionContext;
import docking.action.DockingAction;
import docking.action.MenuData;
import ghidra.app.CorePluginPackage;
import ghidra.app.context.ProgramLocationActionContext;
import ghidra.app.plugin.PluginCategoryNames;
import ghidra.app.plugin.ProgramPlugin;
import ghidra.framework.plugintool.PluginInfo;
import ghidra.framework.plugintool.PluginTool;
import ghidra.framework.plugintool.util.PluginStatus;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Program;
import ghidra.util.Msg;
import ghidra.util.task.Task;
import ghidra.util.task.TaskLauncher;
import ghidra.util.task.TaskMonitor;

import java.util.List;

/**
 * TypePatch Ghidra 12.2 plugin providing atomic single-function and full-binary
 * struct/type recovery backed by the TypePatch Python daemon (`typepatch serve`).
 */
@PluginInfo(
    status = PluginStatus.STABLE,
    packageName = CorePluginPackage.NAME,
    category = PluginCategoryNames.ANALYSIS,
    shortDescription = "TypePatch neuro-symbolic struct and type recovery",
    description = "Recovers composite C/C++/Rust structs, vtable pointers, and variable types via TypePatch."
)
public class TypePatchPlugin extends ProgramPlugin {

    private static final double DEFAULT_TAU_APPLY = 0.0;
    private static final double DEFAULT_TAU_COMMENT = 0.35;

    private final TypePatchClient client = new TypePatchClient(TypePatchClient.defaultBaseUrl());

    public TypePatchPlugin(PluginTool tool) {
        super(tool);
        createActions();
    }

    private void createActions() {
        DockingAction funcAction = new DockingAction("TypePatch This Function", getName()) {
            @Override
            public boolean isEnabledForContext(ActionContext context) {
                return resolveFunction(context) != null;
            }

            @Override
            public void actionPerformed(ActionContext context) {
                ProgramLocationActionContext ctx = (ProgramLocationActionContext) context;
                Program program = ctx.getProgram();
                Function func = resolveFunction(context);
                if (program == null || func == null) {
                    return;
                }
                TaskLauncher.launch(new Task("TypePatch: Recover " + func.getName(), true, true, false) {
                    @Override
                    public void run(TaskMonitor monitor) {
                        runSingleFunction(program, func, monitor);
                    }
                });
            }
        };
        funcAction.setPopupMenuData(
            new MenuData(new String[] { "TypePatch", "TypePatch This Function" }, null, "TypePatch")
        );
        funcAction.setDescription("Recover struct layouts and variable types for the current function.");
        tool.addAction(funcAction);

        DockingAction sweepAction = new DockingAction("Sweep & Stitch Binary", getName()) {
            @Override
            public boolean isEnabledForContext(ActionContext context) {
                return context instanceof ProgramLocationActionContext ctx && ctx.getProgram() != null;
            }

            @Override
            public void actionPerformed(ActionContext context) {
                ProgramLocationActionContext ctx = (ProgramLocationActionContext) context;
                Program program = ctx.getProgram();
                if (program == null) {
                    return;
                }
                TaskLauncher.launch(new Task("TypePatch: Sweep & Stitch Binary", true, true, false) {
                    @Override
                    public void run(TaskMonitor monitor) {
                        runBinarySweep(program, monitor);
                    }
                });
            }
        };
        sweepAction.setPopupMenuData(
            new MenuData(new String[] { "TypePatch", "Sweep & Stitch Binary" }, null, "TypePatch")
        );
        sweepAction.setMenuBarData(
            new MenuData(new String[] { "Tools", "TypePatch", "Sweep & Stitch Binary" }, null, "TypePatch")
        );
        sweepAction.setDescription("Extract all functions, run Union-Find struct stitching, and apply atomically.");
        tool.addAction(sweepAction);
    }

    private static Function resolveFunction(ActionContext context) {
        if (!(context instanceof ProgramLocationActionContext ctx)) {
            return null;
        }
        Program prog = ctx.getProgram();
        if (prog == null || ctx.getAddress() == null) {
            return null;
        }
        Function fn = prog.getFunctionManager().getFunctionContaining(ctx.getAddress());
        if (fn != null) {
            return fn;
        }
        return prog.getFunctionManager().getFunctionAt(ctx.getAddress());
    }

    private boolean checkDaemonReachable() {
        try {
            client.health();
            return true;
        } catch (Exception ex) {
            Msg.showError(
                this,
                null,
                "TypePatch Daemon Not Running",
                "Cannot connect to TypePatch daemon at " + client.getBaseUrl()
                    + ".\n\nStart it in a terminal first:\n  typepatch serve\n\nDetails: "
                    + ex.getMessage()
            );
            return false;
        }
    }

    private void runSingleFunction(Program program, Function func, TaskMonitor monitor) {
        if (GoBinaryDetector.isGoProgram(program)) {
            List<String> hits = GoBinaryDetector.detectIndicators(program);
            Msg.showWarn(
                this,
                null,
                "TypePatch: Unsupported Go Binary",
                "Go binaries are not supported in TypePatch (" + String.join(", ", hits) + ")."
            );
            return;
        }
        if (!checkDaemonReachable()) {
            return;
        }
        long t0 = System.nanoTime();
        try {
            monitor.setIndeterminate(true);
            monitor.setMessage("Extracting " + func.getName() + "...");
            tool.setStatusInfo("TypePatch: extracting " + func.getName() + "...");
            JsonObject payload = TypePatchExtractor.extractSingle(program, func, monitor);
            if (monitor.isCancelled()) {
                tool.setStatusInfo("TypePatch cancelled for " + func.getName());
                return;
            }
            monitor.setMessage("Inferring types via TypePatch daemon...");
            JsonObject plan = client.analyzeFunction(payload);
            if (monitor.isCancelled()) {
                tool.setStatusInfo("TypePatch cancelled for " + func.getName());
                return;
            }
            monitor.setMessage("Applying recovered types...");
            TypePatchApplier.ApplySummary sum = TypePatchApplier.applyPlan(
                program,
                plan,
                monitor,
                DEFAULT_TAU_APPLY,
                DEFAULT_TAU_COMMENT,
                "TypePatch Function: " + func.getName()
            );
            if (monitor.isCancelled()) {
                tool.setStatusInfo("TypePatch cancelled for " + func.getName());
                return;
            }
            double elapsedSec = (System.nanoTime() - t0) / 1.0e9;
            tool.setStatusInfo(String.format("TypePatch finished %s in %.2fs", func.getName(), elapsedSec));
            Msg.showInfo(
                this,
                null,
                "TypePatch Function Complete",
                String.format(
                    "Function %s updated in %.2fs (%s):\n"
                        + "Structs applied: %d | Vars applied: %d\n"
                        + "Fields applied: %d | Fields commented: %d | Errors: %d\n"
                        + "Press Ctrl+Z to undo all changes atomically.",
                    func.getName(),
                    elapsedSec,
                    sum.rustCommentMode() ? "Rust comment-only" : "C/C++",
                    sum.appliedStructs(),
                    sum.appliedVars(),
                    sum.appliedFields(),
                    sum.commentedFields(),
                    sum.errors().size()
                )
            );
        } catch (Exception ex) {
            tool.setStatusInfo("TypePatch failed for " + func.getName());
            Msg.showError(
                this,
                null,
                "TypePatch Error",
                "Failed to recover types for " + func.getName()
                    + "\nEnsure `typepatch serve` is running at " + client.getBaseUrl()
                    + "\nDetails: " + ex.getMessage()
            );
        }
    }

    private void runBinarySweep(Program program, TaskMonitor monitor) {
        if (GoBinaryDetector.isGoProgram(program)) {
            List<String> hits = GoBinaryDetector.detectIndicators(program);
            Msg.showWarn(
                this,
                null,
                "TypePatch: Unsupported Go Binary",
                "Go binaries are not supported in TypePatch (" + String.join(", ", hits) + ")."
            );
            return;
        }
        if (!checkDaemonReachable()) {
            return;
        }
        long t0 = System.nanoTime();
        try {
            monitor.setIndeterminate(true);
            monitor.setMessage("Extracting functions from " + program.getName() + "...");
            tool.setStatusInfo("TypePatch: extracting " + program.getName() + "...");
            JsonObject payload = TypePatchExtractor.extractBinary(program, monitor);
            if (monitor.isCancelled()) {
                tool.setStatusInfo("TypePatch sweep cancelled.");
                return;
            }
            monitor.setMessage("Stitching binary types via TypePatch daemon...");
            tool.setStatusInfo("TypePatch: inferring and stitching types...");
            JsonObject plan = client.analyzeBinaryAsync(payload, monitor);
            if (plan == null || monitor.isCancelled()) {
                tool.setStatusInfo("TypePatch sweep cancelled.");
                return;
            }
            int skippedFns = 0;
            if (plan.has("diagnostics") && plan.get("diagnostics").isJsonObject()) {
                JsonObject diag = plan.getAsJsonObject("diagnostics");
                if (diag.has("skipped_functions")) {
                    skippedFns = diag.get("skipped_functions").getAsInt();
                }
            }
            monitor.setMessage("Applying stitched structs and signatures atomically...");
            TypePatchApplier.ApplySummary sum = TypePatchApplier.applyPlan(
                program,
                plan,
                monitor,
                DEFAULT_TAU_APPLY,
                DEFAULT_TAU_COMMENT,
                "TypePatch Sweep & Stitch"
            );
            if (monitor.isCancelled()) {
                tool.setStatusInfo("TypePatch sweep cancelled.");
                return;
            }
            double elapsedSec = (System.nanoTime() - t0) / 1.0e9;
            tool.setStatusInfo(String.format(
                "TypePatch sweep complete: %d functions patched in %.2fs",
                sum.appliedFunctions() + sum.commentedFunctions(),
                elapsedSec
            ));
            String skippedNote = skippedFns > 0 ? (" | Skipped fns: " + skippedFns) : "";
            Msg.showInfo(
                this,
                null,
                "TypePatch Binary Sweep Complete",
                String.format(
                    "Sweep finished in %.2fs (%s):\n"
                        + "Functions patched: %d (%d commented) | Structs: %d | Vars: %d\n"
                        + "Fields applied: %d | Fields commented: %d | Errors: %d%s\n"
                        + "Press Ctrl+Z to revert all changes atomically.",
                    elapsedSec,
                    sum.rustCommentMode() ? "Rust comment-only" : "C/C++",
                    sum.appliedFunctions(),
                    sum.commentedFunctions(),
                    sum.appliedStructs(),
                    sum.appliedVars(),
                    sum.appliedFields(),
                    sum.commentedFields(),
                    sum.errors().size(),
                    skippedNote
                )
            );
        } catch (Exception ex) {
            tool.setStatusInfo("TypePatch sweep failed.");
            Msg.showError(
                this,
                null,
                "TypePatch Sweep Error",
                "Sweep failed for " + program.getName()
                    + "\nEnsure `typepatch serve` is running at " + client.getBaseUrl()
                    + "\nDetails: " + ex.getMessage()
            );
        }
    }
}
