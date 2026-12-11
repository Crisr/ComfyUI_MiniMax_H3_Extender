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
            createElement() {
                return {
                    dataset: {},
                    style: { setProperty() {} },
                    append() {},
                    addEventListener() {},
                };
            },
        },
        requestAnimationFrame() {},
        console,
        Set,
    });
    vm.runInContext(source, context);
    return context;
}

function cardItems(count, width = 477, gap = 9) {
    const items = [];
    for (let i = 0; i < count; i += 1) {
        items.push({ index: i, left: i * (width + gap), width });
    }
    return items;
}

test("the add button label reflects the current selection", () => {
    const ctx = contextFor();
    assert.equal(ctx.addButtonLabel(null), "+ Add Clip");
    assert.equal(ctx.addButtonLabel(""), "+ Add Clip");
    assert.equal(ctx.addButtonLabel("clip_2_abc"), "+ Insert Clip");
});

test("the clip number accepts only values inside the clip range", () => {
    const ctx = contextFor();
    assert.equal(ctx.parseClipNumber("3", 5), 3);
    assert.equal(ctx.parseClipNumber(" 2 ", 5), 2);
    assert.equal(ctx.parseClipNumber("1", 1), 1);
    assert.equal(ctx.parseClipNumber("0", 5), -1);
    assert.equal(ctx.parseClipNumber("6", 5), -1);
    assert.equal(ctx.parseClipNumber("abc", 5), -1);
    assert.equal(ctx.parseClipNumber("", 5), -1);
    assert.equal(ctx.parseClipNumber("3.5", 5), -1);
});

test("the right-most visible clip wins at the left edge", () => {
    const ctx = contextFor();
    const items = cardItems(6);
    assert.equal(ctx.clipIndexAtRightEdge(0, 1455, items), 2);
});

test("the right-most visible clip follows the scroll position", () => {
    const ctx = contextFor();
    const items = cardItems(6);
    assert.equal(ctx.clipIndexAtRightEdge(486, 1455, items), 3);
    assert.equal(ctx.clipIndexAtRightEdge(972, 1455, items), 4);
    assert.equal(ctx.clipIndexAtRightEdge(1458, 1455, items), 5);
});

test("a clip at the right edge is reported even when partially visible", () => {
    const ctx = contextFor();
    const items = cardItems(6);
    // Enough scroll that clip 3 is cut in half on the right.
    assert.equal(ctx.clipIndexAtRightEdge(400, 1455, items), 3);
});

test("no visible clip falls back to the last clip number", () => {
    const ctx = contextFor();
    assert.equal(ctx.clipNumberForScroll(0, 1455, [], 4), 4);
    assert.equal(ctx.clipNumberForScroll(0, 1455, cardItems(4), 0), 4);
});

test("the clip number equals the right-most index plus one", () => {
    const ctx = contextFor();
    const items = cardItems(8);
    assert.equal(ctx.clipNumberForScroll(0, 1455, items, 8), 3);
    assert.equal(ctx.clipNumberForScroll(972, 1455, items, 8), 5);
});

test("a copied clip keeps settings but clears text and validation", () => {
    const ctx = contextFor();
    const source = ctx.newClip(1);
    source.name = "Opening shot";
    source.prompt = "a long prompt";
    source.validated = true;
    source.seed = 12345;
    source.seed_mode = "fixed";
    source.duration = 7.5;
    source.motion_context = false;
    source.loras = [{ name: "h3/style.safetensors", strength: 0.8 }];

    const copy = ctx.cloneClipSettings(source, 2);

    assert.notEqual(copy.id, source.id);
    assert.equal(copy.name, "");
    assert.equal(copy.prompt, "");
    assert.equal(copy.validated, false);
    assert.equal(copy.seed, 12345);
    assert.equal(copy.seed_mode, "fixed");
    assert.equal(copy.duration, 7.5);
    assert.equal(copy.motion_context, false);
    assert.equal(copy.loras.length, 1);
    assert.equal(copy.loras[0].name, "h3/style.safetensors");
    assert.notEqual(copy.loras[0], source.loras[0]);
});

test("inserting after a selection places the copy at the next index", () => {
    const ctx = contextFor();
    const clips = [ctx.newClip(0), ctx.newClip(1), ctx.newClip(2)];
    clips[1].prompt = "middle";
    clips[1].seed = 999;

    const insertAt = ctx.insertClipFromSelection(clips, clips[1].id);

    assert.equal(insertAt, 2);
    assert.equal(clips.length, 4);
    assert.equal(clips[2].prompt, "");
    assert.equal(clips[2].seed, 999);
    assert.equal(clips[1].prompt, "middle");
});

test("inserting without a selection appends a fresh clip", () => {
    const ctx = contextFor();
    const clips = [ctx.newClip(0), ctx.newClip(1)];
    clips[1].seed = 42;

    const insertAt = ctx.insertClipFromSelection(clips, null);

    assert.equal(insertAt, 2);
    assert.equal(clips.length, 3);
    assert.notEqual(clips[2].seed, 42);
    assert.equal(clips[2].prompt, "");
});

test("the selection is dropped when its clip no longer exists", () => {
    const ctx = contextFor();
    const clips = [ctx.newClip(0), ctx.newClip(1)];
    assert.equal(ctx.resolveSelectedClipId(clips, clips[1].id), String(clips[1].id));
    assert.equal(ctx.resolveSelectedClipId(clips, "missing"), null);
    assert.equal(ctx.resolveSelectedClipId(clips, null), null);
});

test("the card viewport is exactly three cards wide", () => {
    const ctx = contextFor();
    assert.equal(ctx.clipWindowWidth(), 3 * 477 + 2 * 9);
});

test("dragging the scroll thumb keeps a one-to-one pointer mapping", () => {
    const ctx = contextFor();
    // travel 500px on screen maps to 1000px of scroll, so half the travel is half the scroll.
    assert.equal(ctx.clipDragScrollLeft(0, 100, 500, 1000), 200);
    assert.equal(ctx.clipDragScrollLeft(0, 250, 500, 1000), 500);
    assert.equal(ctx.clipDragScrollLeft(600, 100, 500, 1000), 800);
    // Clamp at both ends.
    assert.equal(ctx.clipDragScrollLeft(0, -400, 500, 1000), 0);
    assert.equal(ctx.clipDragScrollLeft(900, 400, 500, 1000), 1000);
    // No usable travel or nothing to scroll means the scroll position cannot change.
    assert.equal(ctx.clipDragScrollLeft(300, 100, 0, 1000), 0);
    assert.equal(ctx.clipDragScrollLeft(0, 100, 500, 0), 0);
});

test("clip cards resize with the node so three cards fill the width", () => {
    const ctx = contextFor();
    assert.equal(ctx.clipCardWidth(3 * 477 + 2 * 9), 477);
    assert.equal(ctx.clipCardWidth(900), 294);
    assert.equal(ctx.clipCardWidth(600), 220);
    assert.equal(ctx.clipCardWidth(0), 220);
});

test("the remove button label reflects the current selection", () => {
    const ctx = contextFor();
    assert.equal(ctx.removeButtonLabel(null), "− Remove Last");
    assert.equal(ctx.removeButtonLabel(""), "− Remove Last");
    assert.equal(ctx.removeButtonLabel("clip_2_abc"), "− Remove Clip");
});

test("remove targets the selected clip, then the last added clip, then the last clip", () => {
    const ctx = contextFor();
    const clips = [ctx.newClip(0), ctx.newClip(1), ctx.newClip(2)];
    const [a, b, c] = clips.map((clip) => String(clip.id));

    assert.equal(ctx.resolveRemoveClipIndex(clips, b, null), 1);
    assert.equal(ctx.resolveRemoveClipIndex(clips, null, c), 2);
    assert.equal(ctx.resolveRemoveClipIndex(clips, null, b), 1);
    assert.equal(ctx.resolveRemoveClipIndex(clips, null, null), 2);
    // A stale selection or stale last-added id falls back to the last clip.
    assert.equal(ctx.resolveRemoveClipIndex(clips, "missing", "also_missing"), 2);
    assert.ok(a);
});

test("removing the first clip clears protection sources that pointed at it", () => {
    const ctx = contextFor();
    const clips = [ctx.newClip(0), ctx.newClip(1), ctx.newClip(2)];
    const [a, b] = clips.map((clip) => String(clip.id));
    clips[1].protection_source = a;
    clips[2].protection_source = a;

    const removed = ctx.removeClipAt(clips, 0);

    assert.equal(String(removed.id), a);
    assert.equal(clips.length, 2);
    assert.equal(clips[0].protection_source, null);
    assert.equal(clips[1].protection_source, null);
    assert.equal(String(clips[0].id), b);
});

test("the footer sizes the scrollbar and number box for the larger layout", () => {
    const ctx = contextFor();
    const metrics = ctx.clipFooterMetrics();
    assert.equal(metrics.scrollbarHeight, 14);
    assert.equal(metrics.numberWidth, 92);
    assert.equal(metrics.numberHeight, 40);
    assert.equal(metrics.footerHeight, metrics.numberHeight + metrics.gap);
    assert.ok(metrics.footerHeight >= 46);
});

test("inserting or removing a clip invalidates the causal Ref2VA tail", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2, 3, 4].map((i) => ctx.newClip(i));
    for (const clip of clips) clip.validated = true;
    const runtime = {
        state: { generation_mode: "ref2va", motion_context: true, clips },
        validatedClipIds: new Set(clips.map((clip) => String(clip.id))),
    };

    const touched = ctx.invalidateAfterClipEdit(runtime, 2);

    assert.equal(touched, 3);
    assert.deepEqual(clips.map((clip) => Boolean(clip.validated)), [true, true, false, false, false]);
});

test("independent modes keep their validated clips after an edit", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2].map((i) => ctx.newClip(i));
    for (const clip of clips) clip.validated = true;
    const runtime = { state: { generation_mode: "ref2va", motion_context: false, clips } };

    assert.equal(ctx.invalidateAfterClipEdit(runtime, 1), 0);
    assert.deepEqual(clips.map((clip) => Boolean(clip.validated)), [true, true, true]);
});

test("FL2VA edits invalidate the Previous-linked run only", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2, 3].map((i) => ctx.newClip(i));
    for (const clip of clips) clip.validated = true;
    clips[2].first_source = "previous_clip";
    const runtime = {
        state: { generation_mode: "fl2va", motion_context: true, clips },
        validatedClipIds: new Set(clips.map((clip) => String(clip.id))),
        cachedClipIds: new Set(clips.map((clip) => String(clip.id))),
        continuitySignatures: new Map(clips.map((clip) => [String(clip.id), "sig"])),
        validatedCount: clips.length,
        cachedCount: clips.length,
    };

    const touched = ctx.invalidateAfterClipEdit(runtime, 1);

    assert.equal(touched, 2);
    assert.deepEqual(clips.map((clip) => Boolean(clip.validated)), [true, false, false, true]);
    assert.equal(runtime.validatedCount, 2);
    assert.equal(runtime.cachedCount, 2);
});

test("clip scroll offsets stay inside the scrollable range", () => {
    const ctx = contextFor();

    assert.equal(ctx.clampClipScrollLeft(0, 1000, 400), 0);
    assert.equal(ctx.clampClipScrollLeft(900, 1000, 400), 600);
    assert.equal(ctx.clampClipScrollLeft(-5, 1000, 400), 0);
    assert.equal(ctx.clampClipScrollLeft(0, 300, 400), 0);
});

test("a selected clip keeps the carousel in place during progress", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2].map((i) => ctx.newClip(i));
    const runtime = { state: { clips }, selectedClipId: String(clips[1].id) };

    assert.equal(ctx.progressFocusIndex(runtime, 2), null);
    runtime.selectedClipId = null;
    assert.equal(ctx.progressFocusIndex(runtime, 2), 2);
    runtime.selectedClipId = "missing";
    assert.equal(ctx.progressFocusIndex(runtime, 1), 1);
});

test("a pinned carousel ignores progress focus", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2].map((i) => ctx.newClip(i));
    const runtime = { state: { clips }, selectedClipId: null, clipScrollPin: 240 };

    assert.equal(ctx.progressFocusIndex(runtime, 2), null);
    runtime.clipScrollPin = 0;
    assert.equal(ctx.progressFocusIndex(runtime, 2), null);
    runtime.clipScrollPin = null;
    assert.equal(ctx.progressFocusIndex(runtime, 2), 2);
});

test("a zero-width measurement reuses the last card width", () => {
    const ctx = contextFor();

    assert.equal(ctx.currentClipCardWidth({ cardWidth: 333, cards: { clientWidth: 0 }, root: { clientWidth: 0 } }), 333);
    assert.equal(ctx.currentClipCardWidth({ cardWidth: 333, cards: { clientWidth: 900 }, root: { clientWidth: 0 } }), ctx.clipCardWidth(900));
    assert.equal(ctx.currentClipCardWidth({}), ctx.clipCardWidth(ctx.clipWindowWidth()));
});

test("protection source helpers map clip numbers to earlier ids", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2].map((i) => ctx.newClip(i));

    assert.equal(ctx.protectionPreviousId(clips, 0), null);
    assert.equal(ctx.protectionPreviousId(clips, 2), clips[1].id);
    assert.equal(ctx.protectionUsesPrevious(clips, 2, clips[1].id), true);
    assert.equal(ctx.protectionUsesPrevious(clips, 2, clips[0].id), false);
    assert.equal(ctx.protectionUsesPrevious(clips, 0, null), false);
    assert.equal(ctx.protectionSourceNumber(clips, { protection_source: clips[0].id }), 1);
    assert.equal(ctx.protectionSourceNumber(clips, { protection_source: "" }), 0);
    assert.equal(ctx.protectionSourceId(clips, 2, 1), clips[0].id);
    assert.equal(ctx.protectionSourceId(clips, 2, 2), clips[1].id);
    assert.equal(ctx.protectionSourceId(clips, 2, 3), null);
    assert.equal(ctx.protectionSourceId(clips, 2, 0), null);
    assert.equal(ctx.protectionSourceId(clips, 0, 1), null);
});

test("new clips default their protection source to clip 1", () => {
    const ctx = contextFor();
    const clips = ctx.normalizeClipList([{ prompt: "a" }, { prompt: "b" }, { prompt: "c" }]);

    assert.equal(clips[0].protection_source, null);
    assert.equal(clips[1].protection_source, clips[0].id);
    assert.equal(clips[2].protection_source, clips[0].id);
});

test("inserting a clip points the new clip at clip 1", () => {
    const ctx = contextFor();
    const clips = [0, 2].map((i) => ctx.newClip(i));

    assert.equal(ctx.insertClipFromSelection(clips, null), 2);
    assert.equal(clips[2].protection_source, clips[0].id);

    assert.equal(ctx.insertClipFromSelection(clips, clips[0].id), 1);
    assert.equal(clips[1].protection_source, clips[0].id);
});

test("a pasted clip keeps the protection source it carries", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2, 3].map((i) => ctx.newClip(i));
    clips[3].protection_source = clips[1].id; // clip 4 protects from clip 2

    // Paste clip 4 at the end: clip 2 is still an earlier clip, so it stays.
    assert.equal(ctx.insertClipFromSelection(clips, clips[3].id), 4);
    assert.equal(clips[4].protection_source, clips[1].id);
    assert.equal(ctx.protectionSourceNumber(clips, clips[4]), 2);
});

test("a pasted clip with a stale source falls back to clip 1", () => {
    const ctx = contextFor();
    const clips = [0, 1, 2, 3].map((i) => ctx.newClip(i));
    clips[3].protection_source = clips[2].id;

    // Paste clip 4 after clip 2: its source would land after the paste point.
    assert.equal(ctx.insertClipFromSelection(clips, clips[1].id), 2);
    assert.equal(clips[2].protection_source, clips[0].id);
});
