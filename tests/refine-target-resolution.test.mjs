import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
    process.env.H3_EXTENDER_SOURCE || new URL("../web/extender.js", import.meta.url),
    "utf8",
).replace(/^import .*;\r?\n/gm, "");

const REF_ID = "a".repeat(64);

function contextFor(node) {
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
    context.node = node;
    return context;
}

function nodeWith({ mode = "auto_from_ref", width = 896, height = 576, megapixels = 0.42, refine = true, steppe = false } = {}) {
    return {
        inputs: [],
        widgets: [
            { name: "resolution_mode", value: mode },
            { name: "width", value: width },
            { name: "height", value: height },
            { name: "megapixels", value: megapixels },
            { name: "refine_enabled", value: refine },
            { name: "steppe_refine_enabled", value: steppe },
        ],
    };
}

function targetFor(node, runtime) {
    const context = contextFor(node);
    context.runtime = runtime;
    return vm.runInContext("currentRefineTargetResolution(node, runtime)", context);
}

test("Auto reports the size the reference resolves to, not the manual widgets", () => {
    // 2720x1536 at 0.42 MP resolves to 864x480; refine x1.2 then gives 1024x576.
    // Before this fix the label used the manual 896x576 widgets and claimed 1088x704.
    const target = targetFor(nodeWith({ megapixels: 0.42 }), {
        state: { generation_mode: "ref2va", clips: [] },
        refsState: { refs: [{ id: REF_ID, width: 2720, height: 1536 }] },
        refineScaleWidget: { value: 1.2 },
    });
    assert.equal(target.width, 1024); assert.equal(target.height, 576);
});

test("Auto reports nothing while the guide dimensions are unknown", () => {
    const target = targetFor(nodeWith(), {
        state: { generation_mode: "ref2va", clips: [] },
        refsState: { refs: [{ id: REF_ID, width: 0, height: 0 }] },
        resolvedWidth: 0,
        resolvedHeight: 0,
        refineScaleWidget: { value: 1.2 },
    });
    assert.equal(target, null);
});

test("Auto falls back to the manual widgets when no guide exists", () => {
    const target = targetFor(nodeWith(), {
        state: { generation_mode: "ref2va", clips: [] },
        refsState: { refs: [] },
        refineScaleWidget: { value: 1.2 },
    });
    assert.equal(target.width, 1088); assert.equal(target.height, 704);
});

test("Manual keeps using the width and height widgets", () => {
    const target = targetFor(nodeWith({ mode: "manual" }), {
        state: { generation_mode: "ref2va", clips: [] },
        refsState: { refs: [{ id: REF_ID, width: 2720, height: 1536 }] },
        refineScaleWidget: { value: 1.2 },
    });
    assert.equal(target.width, 1088); assert.equal(target.height, 704);
});

test("Refine OFF reports the base resolution unchanged", () => {
    const target = targetFor(nodeWith({ mode: "manual", refine: false }), {
        state: { generation_mode: "ref2va", clips: [] },
        refsState: { refs: [] },
        refineScaleWidget: { value: 1.2 },
    });
    assert.equal(target.width, 896); assert.equal(target.height, 576);
});

test("STEPPEREFINE reports a 2x target and ignores the refine scale", () => {
    const target = targetFor(nodeWith({ mode: "manual", steppe: true }), {
        state: { generation_mode: "ref2va", clips: [] },
        refsState: { refs: [] },
        refineScaleWidget: { value: 1.2 },
    });
    assert.equal(target.width, 1792); assert.equal(target.height, 1152);
});

