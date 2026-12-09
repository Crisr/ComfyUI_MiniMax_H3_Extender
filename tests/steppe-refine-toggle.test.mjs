import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../web/extender.js", import.meta.url), "utf8")
    .replace(/^import .*;\r?\n/gm, "");

function contextFor() {
    const context = vm.createContext({
        app: { registerExtension() {}, graph: null },
        api: {},
        document: {
            getElementById() { return {}; },
            createElement() { return { dataset: {}, style: { setProperty() {} }, append() {}, addEventListener() {} }; },
        },
        requestAnimationFrame() {},
        console,
        Set,
    });
    vm.runInContext(source, context);
    return context;
}

test("STEPPEREFINE implies REFINE", () => {
    const context = contextFor();
    const next = context.toggleUpscaleMode({ refine_enabled: false, steppe_refine_enabled: false }, "steppe");
    assert.deepEqual({ ...next }, { refine_enabled: true, steppe_refine_enabled: true });
});

test("turning STEPPEREFINE off leaves REFINE active", () => {
    const context = contextFor();
    const next = context.toggleUpscaleMode({ refine_enabled: true, steppe_refine_enabled: true }, "steppe");
    assert.deepEqual({ ...next }, { refine_enabled: true, steppe_refine_enabled: false });
});

test("REFINE while STEPPEREFINE runs swaps the H3 pass back in", () => {
    const context = contextFor();
    const next = context.toggleUpscaleMode({ refine_enabled: true, steppe_refine_enabled: true }, "refine");
    assert.deepEqual({ ...next }, { refine_enabled: true, steppe_refine_enabled: false });
});

test("STEPPEREFINE is never active without REFINE", () => {
    const context = contextFor();
    for (const target of ["refine", "steppe"]) {
        for (const start of [{}, { refine_enabled: true }, { refine_enabled: true, steppe_refine_enabled: true }]) {
            const next = context.toggleUpscaleMode(start, target);
            assert.ok(!next.steppe_refine_enabled || next.refine_enabled);
        }
    }
});

test("the refine scale is fixed at 2x in STEPPEREFINE", () => {
    const context = contextFor();
    assert.equal(context.refineScaleForState({ steppe_refine_enabled: true }, 1.2), 2);
    assert.equal(context.refineScaleForState({ steppe_refine_enabled: false }, 1.2), 1.2);
});
