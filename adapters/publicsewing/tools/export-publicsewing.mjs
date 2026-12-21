#!/usr/bin/env node
// Export a complete resolved PublicSewing draft without reducing curves to polylines.
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const args = process.argv.slice(2)
const flag = (name, fallback) => {
  const i = args.indexOf(name)
  return i < 0 ? fallback : args[i + 1]
}
const design = flag('--design', 'chore-coat')
const set = flag('--set', 'cisMaleAdult38')
const sourceRoot = resolve(flag('--publicsewing', process.env.PUBLICSEWING_DIR || '../../../publicsewing'))
// --measure name=value (repeatable): override one measurement of the set, for tests only
const overrides = Object.fromEntries(args.flatMap((a, i) => a === '--measure' ? [args[i + 1].split('=')] : [])
  .map(([k, v]) => [k, Number(v)]))
// --option name=value (repeatable): set one design option (a number, true or false), for tests
const optionArgs = Object.fromEntries(args.flatMap((a, i) => a === '--option' ? [args[i + 1].split('=')] : [])
  .map(([k, v]) => [k, v === 'true' ? true : v === 'false' ? false : Number(v)]))
const tag = [...Object.entries(overrides), ...Object.entries(optionArgs)].map(([k, v]) => `-${k}${v}`).join('')
const output = resolve(flag('--out', `pilot/${design}/${set}${tag}-source-pattern.json`))
const renderFile = join(sourceRoot, 'designs', 'tools', 'render.mjs')
if (!existsSync(renderFile)) throw new Error(`PublicSewing checkout not found: ${renderFile}`)
const { loadDesign, measurementSet } = await import(pathToFileURL(renderFile).href)
const Design = await loadDesign(design)
if (!Design) throw new Error(`Unknown design: ${design}`)
const measurements = { ...measurementSet(set) }
for (const [k, v] of Object.entries(overrides)) {
  if (!(k in measurements) || !Number.isFinite(v)) throw new Error(`Bad --measure ${k}=${v}`)
  measurements[k] = v
}
for (const [k, v] of Object.entries(optionArgs)) if (v === undefined || Number.isNaN(v)) throw new Error(`Bad --option ${k}`)
const pattern = new Design({ measurements, sa: 10, complete: true, options: optionArgs }).draft()
const store = pattern.setStores[0]
if (store.logs.error.length || store.logs.warn.length) throw new Error(`Draft diagnostics: ${JSON.stringify(store.logs)}`)
const xy = p => ({ x: p.x, y: p.y })
const pathOps = path => path.ops.map(o => ({
  type: o.type,
  ...(o.to && { to: xy(o.to) }),
  ...(o.cp1 && { cp1: xy(o.cp1) }),
  ...(o.cp2 && { cp2: xy(o.cp2) }),
}))
const pieces = {}
for (const [fullName, part] of Object.entries(pattern.parts[0])) {
  // A design's parts keep the prefix of the design that drafts them (the pantry jacket's back is
  // topcoat.back): take every visible part with a seam line, named without its prefix.
  if (part.hidden || !part.paths.seam) continue
  const name = fullName.slice(fullName.lastIndexOf('.') + 1)
  if (pieces[name]) throw new Error(`Two visible parts named ${name}`)
  if (name === 'testSquare') continue
  const cut = store.cutlist[fullName]
  if (!cut) throw new Error(`Missing cut instructions for ${name}`)
  pieces[name] = {
    sewingPath: pathOps(part.paths.seam),
    allowancePath: part.paths.sa ? pathOps(part.paths.sa) : null,
    paths: Object.fromEntries(Object.entries(part.paths)
      .filter(([key]) => key !== 'seam' && key !== 'sa')
      .map(([key, path]) => [key, pathOps(path)])),
    namedPoints: Object.fromEntries(Object.entries(part.points).map(([key, point]) => [key, xy(point)])),
    snippets: Object.fromEntries(Object.entries(part.snippets).map(([key, snippet]) => [key, { type: snippet.def, anchor: xy(snippet.anchor) }])),
    cut: {
      materials: Object.fromEntries(Object.entries(cut.materials).map(([material, entries]) => [material, entries.map(({ cut, onFold, onBias, identical }) => ({ cut, onFold, onBias, identical }))])),
      grainDegrees: cut.grain,
      grainOrigin: cut.grainOrigin,
      ...(cut.cutOnFold && { foldLine: cut.cutOnFold.map(xy) }),
    },
  }
}
const expected = ['back', 'front', 'facing', 'collar', 'sleeve', 'breastPocket', 'lowerPocket']
if (design === 'chore-coat' && (Object.keys(pieces).length !== expected.length || expected.some(name => !pieces[name]))) {
  throw new Error(`Incomplete chore coat piece inventory: ${Object.keys(pieces).join(', ')}`)
}
// The design's pattern map (its own, or inherited through extends), every anchor resolved on this
// draft: which piece, between which points or along which path, and where its mark sits on the seam
const mapModule = await import(pathToFileURL(join(sourceRoot, 'designs', 'lib', 'pattern-map.mjs')).href)
const prepared = mapModule.mapFor(Design)
const patternMap = prepared ? {
  stitches: prepared.stitches,
  codes: Object.fromEntries(Object.entries(prepared.codes).map(([code, c]) => [code, {
    name: c.name, kind: c.kind, stitch: c.stitch, ...(c.drape && { drape: c.drape }),
    at: c.at.map((a) => {
      let mark = null
      try { mark = mapModule.resolve(pattern, { codes: { [code]: { ...c, at: [a] } } })[0] ?? null } catch { mark = null }
      const piece = a.part.slice(a.part.lastIndexOf('.') + 1)
      return { piece, ...(a.between && { between: a.between }), ...(a.path && { path: a.path, along: a.along }),
        ...(a.point && { point: a.point }), ...(a.snippet && { snippet: a.snippet }), ...(a.optional && { optional: true }),
        drafted: Boolean(pieces[piece]), mark: mark && { x: mark.x, y: mark.y } }
    }),
  }])),
} : null
const sha256 = file => createHash('sha256').update(readFileSync(file)).digest('hex')
const sourceFiles = design === 'chore-coat' ? [
  `designs/${design}/spec.yaml`, `designs/${design}/src/index.mjs`, `designs/${design}/BRIEF.md`,
  'designs/lib/spec.mjs', 'designs/lib/coat.mjs', 'designs/lib/pockets.mjs', 'designs/package.json',
] : []
const packageJson = JSON.parse(readFileSync(join(sourceRoot, 'designs', 'package.json'), 'utf8'))
const coat = key => store.get(`coat.${key}`)
const backMetrics = design === 'chore-coat' ? coat('back') : null
const frontMetrics = design === 'chore-coat' ? coat('front') : null
const sleeveMetrics = design === 'chore-coat' ? coat('sleeve') : null
const collarMetrics = design === 'chore-coat' ? coat('collar') : null
const facingMetrics = design === 'chore-coat' ? coat('facing') : null
if (design === 'chore-coat') {
  const checks = [
    ['side seams', Math.abs(frontMetrics.side - backMetrics.side), 0.5],
    ['shoulder seams', Math.abs(frontMetrics.shoulder - backMetrics.shoulder), 0.5],
    ['collar neckline', Math.abs(collarMetrics.neck - collarMetrics.target), 1],
    ['sleeve cap and armhole', Math.abs(sleeveMetrics.cap - sleeveMetrics.armhole), 3],
    ['sleeve underarm', Math.abs(sleeveMetrics.underarm[0] - sleeveMetrics.underarm[1]), 0.5],
  ]
  for (const [label, difference, tolerance] of checks) {
    if (difference > tolerance) throw new Error(`${label}: ${difference.toFixed(3)} mm exceeds ${tolerance} mm`)
  }
  if (facingMetrics.edge < frontMetrics.edge) throw new Error('Facing does not cover the front edge')
}
const construction = design === 'chore-coat' ? {
  seamPairs: [
    { id: 'sides', a: { piece: 'back', operations: [3, 4, 5] }, b: { piece: 'front', operations: [4, 5, 6] }, copies: 2, measuredDifferenceMm: Math.abs(frontMetrics.side - backMetrics.side) },
    { id: 'shoulders', a: { piece: 'back', operations: [9] }, b: { piece: 'front', operations: [10] }, copies: 2, measuredDifferenceMm: Math.abs(frontMetrics.shoulder - backMetrics.shoulder) },
    { id: 'sleeve-underarm', a: { piece: 'sleeve', operations: [2] }, b: { piece: 'sleeve', operations: [8] }, copies: 2, measuredDifferenceMm: Math.abs(sleeveMetrics.underarm[0] - sleeveMetrics.underarm[1]) },
  ],
  otherCorrespondences: [
    { id: 'collar-to-neckline', pieces: ['collar', 'back', 'front'], measuredDifferenceMm: Math.abs(collarMetrics.neck - collarMetrics.target), needsEdgeSplit: true },
    { id: 'sleeve-cap-to-armhole', pieces: ['sleeve', 'back', 'front'], measuredDifferenceMm: Math.abs(sleeveMetrics.cap - sleeveMetrics.armhole), needsEdgeSplit: true },
    { id: 'facing-to-front-edge', pieces: ['facing', 'front'], condition: 'facing covers front edge', passes: facingMetrics.edge >= frontMetrics.edge, needsEdgeSplit: true },
  ],
  placement: [
    { piece: 'breastPocket', onto: 'front', side: 'left', markPath: 'breastPocket', provenance: 'BRIEF.md and cut count; explicit side is absent from cut metadata' },
    { piece: 'lowerPocket', onto: 'front', side: 'both', markPath: 'lowerPocket' },
  ],
  unresolved: ['Collar neckline and sleeve-cap seam edge splits need an explicit target mapping', 'Garment assembly order, fabric mechanics, and physical fit are not represented by this draft export'],
} : null
const result = {
  schema: 'publicsewing-resolved-pattern/1',
  source: {
    repository: 'dissentingd/publicsewing',
    ...(design === 'chore-coat' && { reference: 'Harry Simons, Drafting Cotton Garments and Mackinaws (1918), Work Coat, Diagram VIII; book pp. 12–13' }),
    files: Object.fromEntries(sourceFiles.map(file => [file, sha256(join(sourceRoot, file))])),
  },
  design, measurementSet: set, units: 'mm', coordinates: 'x right, y down',
  ...(tag && { measurementOverrides: overrides }),
  measurements, requestedOptions: optionArgs, resolvedOptions: pattern.settings[0].options,
  dependencies: {
    freesewingBrian: packageJson.dependencies['@freesewing/brian'],
    freesewingCore: packageJson.dependencies['@freesewing/core'],
    freesewingModels: packageJson.dependencies['@freesewing/models'],
  },
  seamAllowanceMm: 10,
  pieces, construction, patternMap,
  diagnostics: { errors: store.logs.error, warnings: store.logs.warn },
}
mkdirSync(resolve(output, '..'), { recursive: true })
writeFileSync(output, JSON.stringify(result, null, 2) + '\n')
console.log(`${output}: ${Object.keys(pieces).length} garment pieces`)
