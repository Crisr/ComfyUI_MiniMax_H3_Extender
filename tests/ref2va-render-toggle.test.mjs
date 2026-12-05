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

test("render label reports the selected Ref2VA path", () => {
    const context = contextFor();
    assert.equal(context.renderButtonLabel("opsd"), "RENDER: OPSD");
    assert.equal(context.renderButtonLabel("normal"), "RENDER: NORMAL");
    assert.equal(context.renderButtonLabel(undefined), "RENDER: NORMAL");
});

test("render value normalizes to the two supported paths", () => {
    const context = contextFor();
    assert.equal(context.normalizeRef2vaRender("OPSD"), "opsd");
    assert.equal(context.normalizeRef2vaRender(" opsd "), "opsd");
    assert.equal(context.normalizeRef2vaRender("normal"), "normal");
    assert.equal(context.normalizeRef2vaRender(""), "normal");
    assert.equal(context.normalizeRef2vaRender(null), "normal");
});

test("the render toggle is only enabled in Ref2VA", () => {
    const context = contextFor();
    assert.equal(context.renderButtonEnabled("ref2va"), true);
    assert.equal(context.renderButtonEnabled("fl2va"), false);
});

test("the render path survives a clips_json round trip", () => {
    const context = contextFor();
    const state = context.parseState("{}");
    state.ref2va_render = "opsd";
    const restored = context.parseState(context.serializeState(state));
    assert.equal(restored.ref2va_render, "opsd");
});

test("the saved clips state wins over a stale render widget", () => {
    const context = contextFor();
    assert.equal(context.persistentRef2vaRender('{"ref2va_render":"opsd"}', "normal"), "opsd");
    assert.equal(context.persistentRef2vaRender("{}", "opsd"), "opsd");
    assert.equal(context.persistentRef2vaRender("{}", undefined), "normal");
});
