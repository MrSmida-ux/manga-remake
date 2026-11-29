/*
 * 校对-打开整册.jsx
 * 作用：选一个文件夹，按文件名顺序打开里面的 PSD，每张都停在“上层图层蒙版”+ 100%（再 Alt+滚轮微调）
 *      打开后用 Ctrl+Tab 在文档之间切换即可
 * 用法：文件 > 脚本 > 浏览...  选中本文件
 * 注意：一次开太多张吃内存，脚本会问你要开多少张
 */

#target photoshop

var ZOOM_PERCENT = 100;   // 档位：100 / 200 / 300（100 之后用 Alt+滚轮微调到 146~150）
var LAYER_KEYWORD = "上层";
var SHOW_MASK_VIEW = false;  // false = 打开显示原图（编辑目标仍是蒙版，想临时看蒙版按 \）；true = 打开直接显示蒙版灰度

function hasUserMask(layer) {
    try {
        var ref = new ActionReference();
        ref.putIdentifier(charIDToTypeID("Lyr "), layer.id);
        var d = executeActionGet(ref);
        var key = stringIDToTypeID("hasUserMask");
        return d.hasKey(key) ? d.getBoolean(key) : false;
    } catch (e) {
        return false;
    }
}

function collectLayers(container, out) {
    for (var i = 0; i < container.layers.length; i++) {
        var l = container.layers[i];
        out.push(l);
        if (l.typename === "LayerSet") collectLayers(l, out);
    }
    return out;
}

function pickMaskLayer(doc) {
    var all = collectLayers(doc, []);
    var i;
    for (i = 0; i < all.length; i++) {
        if (all[i].name.indexOf(LAYER_KEYWORD) >= 0 && hasUserMask(all[i])) return all[i];
    }
    for (i = 0; i < all.length; i++) {
        if (hasUserMask(all[i])) return all[i];
    }
    return null;
}

function selectMaskChannel() {
    var desc = new ActionDescriptor();
    var ref = new ActionReference();
    ref.putEnumerated(charIDToTypeID("Chnl"), charIDToTypeID("Chnl"), charIDToTypeID("Msk "));
    desc.putReference(charIDToTypeID("null"), ref);
    // MkVs = true  ：把蒙版通道“显示”出来，画布变成蒙版灰度图
    // MkVs = false ：只把蒙版设为编辑目标，画布保持原图（推荐，配合 \ 键随时看蒙版）
    desc.putBoolean(charIDToTypeID("MkVs"), SHOW_MASK_VIEW);
    executeAction(charIDToTypeID("slct"), desc, DialogModes.NO);
}

function setZoom(pct) {
    try {
        var desc = new ActionDescriptor();
        var ref = new ActionReference();
        ref.putProperty(charIDToTypeID("Prpr"), stringIDToTypeID("zoom"));
        ref.putEnumerated(charIDToTypeID("Dcmn"), charIDToTypeID("Ordn"), charIDToTypeID("Trgt"));
        desc.putReference(charIDToTypeID("null"), ref);
        desc.putUnitDouble(stringIDToTypeID("zoom"), charIDToTypeID("#Prc"), pct);
        executeAction(charIDToTypeID("setd"), desc, DialogModes.NO);
        return true;
    } catch (e) {
        try { app.runMenuItem(stringIDToTypeID("actualPixels")); } catch (e2) {}
        if (pct >= 200) { try { app.runMenuItem(stringIDToTypeID("zoomIn")); } catch (e3) {} }
        return false;
    }
}

function applyView(doc) {
    var layer = pickMaskLayer(doc);
    if (layer) {
        doc.activeLayer = layer;
        selectMaskChannel();
    }
    setZoom(ZOOM_PERCENT);
}

function naturalCompare(a, b) {
    var ax = a.name.toLowerCase().match(/(\d+|\D+)/g) || [];
    var bx = b.name.toLowerCase().match(/(\d+|\D+)/g) || [];
    var n = Math.min(ax.length, bx.length);
    for (var i = 0; i < n; i++) {
        var an = parseInt(ax[i], 10);
        var bn = parseInt(bx[i], 10);
        if (!isNaN(an) && !isNaN(bn)) {
            if (an !== bn) return an - bn;
        } else if (ax[i] !== bx[i]) {
            return ax[i] < bx[i] ? -1 : 1;
        }
    }
    return ax.length - bx.length;
}

(function () {
    var folder = Folder.selectDialog("选择 PSD 所在文件夹");
    if (!folder) return;

    var files = folder.getFiles(function (f) { return /\.psd$/i.test(f.name) && f instanceof File; });
    files.sort(naturalCompare);
    if (!files.length) {
        alert("这个文件夹里没有 PSD。");
        return;
    }

    var answer = prompt(
        "这个文件夹里有 " + files.length + " 张 PSD。\n本次打开前多少张？（回车=10）",
        "10"
    );
    if (answer === null) return;
    var count = parseInt(answer, 10);
    if (isNaN(count) || count < 1) count = 10;
    if (count > files.length) count = files.length;

    var oldDialogs = app.displayDialogs;
    app.displayDialogs = DialogModes.NO;
    for (var i = 0; i < count; i++) {
        try {
            var d = app.open(files[i]);
            applyView(d);
        } catch (e) {}
    }
    app.displayDialogs = oldDialogs;
})();
