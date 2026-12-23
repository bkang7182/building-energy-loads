import { readFileSync } from 'node:fs';

const csv = readFileSync(new URL('./energy.csv', import.meta.url), 'utf8').trim().split(/\r?\n/);
if (csv.shift() !== 'X1,X2,X3,X4,X5,X6,X7,X8,Y1,Y2') throw Error('Unexpected CSV columns');
const rows = csv.map(line => {
  const cells = line.split(',');
  if (cells.length !== 10 || cells.some(c => !c.trim() || !Number.isFinite(Number(c)))) {
    throw Error('Expected ten numeric values per row');
  }
  const values = cells.map(Number);
  return { x: values.slice(0, 8), y: values.slice(8), shape: values.slice(0, 5).join(',') };
});
const shapes = new Set(rows.map(row => row.shape));
if (rows.length !== 768 || shapes.size !== 12) throw Error('Unexpected dataset dimensions');

function average(samples, target) {
  return samples.reduce((sum, row) => sum + row.y[target], 0) / samples.length;
}

function fit(training) {
  const ranges = training[0].x.map((_, i) => {
    const values = training.map(row => row.x[i]);
    return Math.max(...values) - Math.min(...values) || 1;
  });
  function distance(a, b) {
    return a.reduce((sum, value, i) => {
      const categorical = i === 5 || i === 7;
      const delta = categorical ? Number(value !== b[i]) : (value - b[i]) / ranges[i];
      return sum + delta ** 2;
    }, 0);
  }
  return x => {
    const ranked = training.map(row => ({ row, d: distance(x, row.x) })).sort((a, b) => a.d - b.d);
    // Include every neighbor tied at the fifth distance.
    const nearby = ranked.filter(item => item.d <= ranked[4].d + 1e-12).map(item => item.row);
    return [average(nearby, 0), average(nearby, 1)];
  };
}

const totals = { neighbors: [0, 0], baseline: [0, 0] };
for (const shape of shapes) {
  const training = rows.filter(row => row.shape !== shape);
  const predict = fit(training);
  const baseline = [average(training, 0), average(training, 1)];
  for (const row of rows.filter(row => row.shape === shape)) {
    const prediction = predict(row.x);
    for (const target of [0, 1]) {
      totals.neighbors[target] += Math.abs(row.y[target] - prediction[target]);
      totals.baseline[target] += Math.abs(row.y[target] - baseline[target]);
    }
  }
}
console.log('Pooled leave-one-shape-out mean absolute error');
for (const [model, errors] of Object.entries(totals)) {
  const [heat, cool] = errors.map(total => (total / rows.length).toFixed(3));
  console.log(model + ': heating ' + heat + ', cooling ' + cool);
}
