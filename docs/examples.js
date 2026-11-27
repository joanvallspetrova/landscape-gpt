"use strict";

const example = document.getElementById("example");
const input = document.getElementById("input-image");
const original = document.getElementById("original-image");
const completions = [1, 2, 3].map((number) => document.getElementById(`result-${number}`));

function showExample() {
  // These files were saved from real model runs. The page only switches images.
  const scene = example.selectedOptions[0].textContent;
  const prefix = `examples/${example.value}`;
  input.src = `${prefix}-input.webp`;
  input.alt = `${scene} with the right half hidden`;
  original.src = `${prefix}-original.webp`;
  original.alt = `Original photo of ${scene}, cropped to a square`;
  for (const [index, image] of completions.entries()) {
    image.src = `${prefix}-${index + 1}.webp?v=large`;
    image.alt = `${scene} with a generated right half, variation ${index + 1}`;
  }
}

example.addEventListener("change", showExample);
showExample();
document.getElementById("example-controls").hidden = false;
