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
            { name: "liteca", value },
        ],
    };
}

test("liteca is part of the saved Extender settings after clip_cache", () => {
    const { context } = makeContext();
    const projectWidgets = Array.from(vm.runInContext("PROJECT_WIDGETS", context));
    const clipCacheIndex = projectWidgets.indexOf("clip_cache");
    assert.ok(clipCacheIndex >= 0);
    assert.strictEqual(projectWidgets[clipCacheIndex + 1], "liteca");
    assert.ok(!projectWidgets.includes("strata_ring"));
});

test("old workflows seed the LiteCa toggle to off", () => {
    const { context } = makeContext();
    for (const missing of [undefined, null, ""]) {
        const node = makeNode(missing);
        context.node = node;
        vm.runInContext("seedLitecaWidget(node)", context);
        assert.strictEqual(node.widgets[0].value, false);
    }
});

test("boolean LiteCa values stay as booleans", () => {
    const { context } = makeContext();
    for (const [raw, expected] of [[true, true], [false, false], ["true", true], ["false", false]]) {
        const node = makeNode(raw);
        context.node = node;
        vm.runInContext("seedLitecaWidget(node)", context);
        assert.strictEqual(node.widgets[0].value, expected);
    }
});

test("LiteCa sits beside CLIP cache and stays available in OPSD", () => {
    assert.match(source, /clipCacheRow\.append\(clipCacheLabel, litecaLabel\);/);
    assert.match(source, /litecaText\.textContent = "Enable LiteCa"/);
    const syncBody = source.slice(
        source.indexOf("function syncLitecaControl()"),
        source.indexOf("const refFileInput"),
    );
    assert.match(syncBody, /const busy = projectBusy\(runtime\);/);
    assert.match(syncBody, /const disabled = busy;/);
    assert.doesNotMatch(syncBody, /clipCacheUnavailable/);
    assert.match(source, /runtime\.syncLitecaControl\?\.\(\);/);
});

test("native liteca row is hidden and wired to the checkbox", () => {
    assert.match(source, /\.lg-node-widget:has\(\[aria-label="liteca"\]\)/);
    assert.match(source, /\.lg-node-widget:has\(\[name="liteca"\]\)/);
    assert.match(source, /if \(getWidget\(node, "liteca"\)\) hideNativeWidget\(node, litecaWidget\)/);
    assert.match(source, /litecaWidget\.value = value;/);
    assert.match(source, /setWidgetValue\(node, "liteca", value\);/);
    assert.match(source, /seedLitecaWidget\(this\);/);
    assert.doesNotMatch(source, /strata_ring|StrataRing|seedStrataRingWidget|syncStrataRingControl/);
});
