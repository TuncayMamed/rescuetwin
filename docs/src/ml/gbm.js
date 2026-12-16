// LightGBM multiclass predictor over a pruned dump_model() JSON export.
// Tree i belongs to class i % num_class (interleaved boosting order).
// Categorical features arrive as the same int codes used at train time
// (model trained on raw ints, so app feeds raw ints — no remap).
// Missing values follow LightGBM's NumericalDecision rules:
//   NaN -> missing_type "NaN" => default_left branch
//          else fval = 0     => missing_type "Zero" => default_left, else 0<=threshold.
// "==" (categorical) splits carry threshold strings like "2" or "8||10" (code sets).

function evalNode(node, vals) {
  while (!("leaf_value" in node)) {
    let v = vals[node.split_feature];
    const isNaN = v === null || v === undefined || Number.isNaN(v);
    const mt = node.missing_type;
    let goLeft;
    if (node.decision_type === "==") {
      // LightGBM CategoricalDecision: NaN and negative values always go right;
      // real values are truncated to int before the set check.
      if (isNaN || v < 0) { node = node.right_child; continue; }
      const set = String(node.threshold).split("||").map(Number);
      goLeft = set.includes(Math.trunc(v));
    } else {
      if (isNaN) {
        if (mt === "NaN") { node = node.default_left ? node.left_child : node.right_child; continue; }
        v = 0;
      }
      // LightGBM NumericDecision: under missing_type "Zero" a real 0 (|v|<=1e-35)
      // is also missing and follows the default branch.
      if (mt === "Zero" && Math.abs(v) <= 1e-35) { node = node.default_left ? node.left_child : node.right_child; continue; }
      goLeft = v <= node.threshold;
    }
    node = goLeft ? node.left_child : node.right_child;
  }
  return node.leaf_value;
}

export class GbmMulticlass {
  constructor(gbm) {
    this.numClass = gbm.num_class;
    this.features = gbm.features;
    this.trees = gbm.trees.map((t) => t.tree_structure);
  }

  // row: {featureName: intOrNumber} — raw ints for cats, numbers for numerics.
  raw(row) {
    const vals = this.features.map((f) => row[f]);
    const scores = new Array(this.numClass).fill(0);
    this.trees.forEach((t, i) => {
      scores[i % this.numClass] += evalNode(t, vals);
    });
    return scores;
  }
}

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}
