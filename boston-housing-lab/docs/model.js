function modelForward(inputs, model) {
  const normalized = inputs.map((value, i) => Math.fround((value - model.center[i]) / model.scale[i]));
  const levels = [normalized];
  const sums = [];
  for (let layer = 0; layer < 3; layer += 1) {
    const [weights, biases] = model.weights.slice(layer * 2, layer * 2 + 2);
    const previous = levels[layer];
    const linear = biases.map((bias, neuron) => previous.reduce(
      (sum, value, input) => sum + value * weights[input][neuron], bias,
    ));
    sums.push(linear);
    levels.push(layer === 2 ? linear : linear.map(value => Math.max(0, value)));
  }
  return { levels, sums, price: levels[3][0] };
}
