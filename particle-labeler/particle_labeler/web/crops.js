// The LodeSTAR crops panel: the patch size and the patches already cut from this frame.

import { $, changed, onChange, state } from "./core.js";
import { crop } from "./frames.js";

$("crop-side").addEventListener("change", () => {
  const side = Number($("crop-side").value);
  if (side >= 5) state.cropSide = side;
  $("crop-side").value = state.cropSide;
  changed();
});

let shown = null;

onChange(() => {
  $("crop-panel").hidden = state.tool !== "crop";
  const crops = state.frame?.crops ?? [];
  if (crops === shown) return;
  shown = crops;
  $("crops").replaceChildren(
    ...crops.map(({ file, x, y, w, h }) => {
      const row = document.createElement("li");
      const text = document.createElement("span");
      text.textContent = w ? `${w} x ${h} at ${x}, ${y}` : `Damaged, at ${x}, ${y}`;
      text.title = file;
      const button = document.createElement("button");
      button.textContent = "Delete";
      button.addEventListener("click", () => {
        button.disabled = true; // a second click would ask for a file that is gone
        crop("", { file }, "DELETE").finally(() => (button.disabled = false));
      });
      row.append(text, button);
      return row;
    }),
  );
});
