// Hide widgets irrelevant to the MOSS-Image branch of HSWQQuantize.
// Does not touch SD1.5 or SDXL behaviour: for any model_type other than
// "MOSS-Image" every original widget stays visible and unchanged.

import { app } from "../../scripts/app.js";

const NODE_NAME = "HSWQQuantize";

// Required widgets in HSWQQuantize that are NOT used by the MOSS-Image branch.
const HIDE_ON_MOSS = [
  "calib_file",
  "num_calib_samples",
  "num_inference_steps",
  "fp16_budget_mb",
  "convrot",
  "bias_correction",
];

const ORIG_COMPUTED_HEIGHT = Symbol("origComputedHeight");

function setWidgetHidden(widget, hidden) {
  if (!widget) return;
  if (hidden) {
    if (!widget[ORIG_COMPUTED_HEIGHT]) {
      widget[ORIG_COMPUTED_HEIGHT] = widget.computeSize
        ? widget.computeSize()[1]
        : (widget.height || 25);
    }
    widget.hidden = true;
    if (!widget._mossPrevType) {
      widget._mossPrevType = widget.type;
      widget._mossPrevComputeSize = widget.computeSize;
      widget.type = "converted-widget";
      widget.computeSize = () => [0, -4];
    }
  } else {
    widget.hidden = false;
    if (widget._mossPrevType !== undefined) {
      widget.type = widget._mossPrevType;
      delete widget._mossPrevType;
      if (widget._mossPrevComputeSize) {
        widget.computeSize = widget._mossPrevComputeSize;
        delete widget._mossPrevComputeSize;
      }
    }
  }
}

function refreshVisibility(node) {
  const mt = node.widgets && node.widgets.find((w) => w.name === "model_type");
  if (!mt) return;
  const isMoss = mt.value === "MOSS-Image";
  for (const name of HIDE_ON_MOSS) {
    setWidgetHidden(node.widgets.find((w) => w.name === name), isMoss);
  }
  node.setDirtyCanvas(true, true);
  node.graph && node.graph.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "hswq.quantize.moss.widget_visibility",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      const self = this;
      const mt = self.widgets && self.widgets.find((w) => w.name === "model_type");
      if (mt) {
        const cb = mt.callback;
        mt.callback = function (value, canvas, node, pos, event) {
          if (cb) cb.apply(this, arguments);
          refreshVisibility(self);
        };
      }
      setTimeout(() => refreshVisibility(self), 0);
      return r;
    };
  },
});
