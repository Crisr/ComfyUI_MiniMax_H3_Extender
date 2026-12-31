import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
    process.env.H3_EXTENDER_SOURCE || new URL("../web/extender.js", import.meta.url),
    "utf8",
).replace(/^import .*;\r?\n/gm, "");

function makeContext() {
    const warnings = [];
    const context = vm.createContext({
        app: { registerExtension() {}, graph: null },
        api: { apiURL(value) { return value; } },
        document: {
            getElementById() { return {}; },
            createElement() { return { dataset: {}, style: { setProperty() {} }, append() {}, addEventListener() {} }; },
        },
        requestAnimationFrame() {},
        alert() {},
        console: { ...console, warn: (...args) => warnings.push(args.join(" ")) },
        Set,
    });
    vm.runInContext(source, context);
    return { context, warnings };
}

function makeNode(value) {
    return {
        widgets: [
            { name: "clip_cache", value },
        ],
    };
}

test("clip_cache is part of the saved Extender settings", () => {
    const { context } = makeContext();
    const projectWidgets = Array.from(vm.runInContext("PROJECT_WIDGETS", context));
    assert.ok(projectWidgets.includes("clip_cache"));
    assert.ok(!projectWidgets.includes("clip_name"));
    assert.ok(!projectWidgets.includes("clip_cache_mode"));
});

test("old workflows seed the clip cache toggle to off", () => {
    const { context } = makeContext();
    for (const missing of [undefined, null, ""]) {
        const node = makeNode(missing);
        context.node = node;
        vm.runInContext("seedClipCacheWidget(node)", context);
        assert.strictEqual(node.widgets[0].value, false);
    }
});

test("boolean clip cache values stay as booleans", () => {
    const { context } = makeContext();
    for (const [raw, expected] of [[true, true], [false, false], ["true", true], ["false", false]]) {
        const node = makeNode(raw);
        context.node = node;
        vm.runInContext("seedClipCacheWidget(node)", context);
        assert.strictEqual(node.widgets[0].value, expected);
    }
});

test("clip cache is unavailable only while REF2VA uses OPSD", () => {
    const { context } = makeContext();
    const unavailable = (state) => {
        context.runtime = { state };
        return vm.runInContext("clipCacheUnavailable(runtime)", context);
    };
    assert.strictEqual(unavailable({ generation_mode: "ref2va", ref2va_render: "opsd" }), true);
    assert.strictEqual(unavailable({ generation_mode: "ref2va", ref2va_render: "normal" }), false);
    assert.strictEqual(unavailable({ generation_mode: "fl2va", ref2va_render: "opsd" }), false);
    assert.strictEqual(unavailable({}), false);
});

test("the clip cache checkbox disables itself for active OPSD", () => {
    assert.match(source, /const unavailable = clipCacheUnavailable\(runtime\);/);
    assert.match(source, /clipCacheInput\.disabled = disabled;/);
    assert.match(source, /clipCacheLabel\.style\.opacity = disabled \? "\.55" : "1";/);
    assert.match(source, /CLIP cache is available only when RENDER is NORMAL/);
});

test("native clip_cache row is hidden and replaced by one checkbox", () => {
    assert.match(source, /\.lg-node-widget:has\(\[aria-label="clip_cache"\]\)/);
    assert.match(source, /\.lg-node-widget:has\(\[name="clip_cache"\]\)/);
    assert.match(source, /if \(getWidget\(node, "clip_cache"\)\) hideNativeWidget\(node, clipCacheWidget\)/);
    assert.match(source, /clipCacheInput\.type = "checkbox"/);
    assert.match(source, /clipCacheText\.textContent = "Enable CLIP cache"/);
    assert.match(source, /root\.append\(toolbar, clipCacheRow, refinePanel,/);
    assert.match(source, /runtime\.syncClipCacheControl\?\.\(\);/);
    assert.doesNotMatch(source, /"clip_name"/);
    assert.doesNotMatch(source, /"clip_cache_mode"/);
    assert.doesNotMatch(source, /clipSelect\b/);
});
