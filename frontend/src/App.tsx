import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import cytoscape, { Core, ElementDefinition } from 'cytoscape'

const API = import.meta.env.VITE_API_URL ?? ''
const palette = ['#c3ef5b', '#f4a261', '#82d8cb', '#9e9cf6', '#f17e90', '#6cb9f5', '#d4a3ef']

type TopicProbability = { topic: string; probability: number; color: string }
type AppState = {
  dataset: string; paper_count: number; edge_count: number; feature_count: number
  topics: string[]; train_count: number; validation_count: number; test_count: number
  metrics: { text_validation_accuracy: number; text_test_accuracy: number }
  default_paper_id: string; model: string; model_artifact: string; model_reused: boolean
}
type GraphPayload = {
  center_id: string; truncated: boolean
  nodes: { id: string; topic: string; confidence: number; is_center: boolean; is_training_label: boolean; known_topic: string | null }[]
  edges: { source: string; target: string }[]
}
type Inference = {
  paper_id: string; text_probabilities: number[]; predicted_topic: string; known_topic: string | null
  beta: number; iterations: number; graph_test_accuracy: number; neighbors: { paper_id: string; predicted_topic: string; probabilities: number[] }[]
  trace: { iteration: number; probabilities: number[]; predicted_topic: string }[]
}

function App() {
  const graphElement = useRef<HTMLDivElement>(null)
  const cyRef = useRef<Core | null>(null)
  const [state, setState] = useState<AppState | null>(null)
  const [graph, setGraph] = useState<GraphPayload | null>(null)
  const [inference, setInference] = useState<Inference | null>(null)
  const [paperId, setPaperId] = useState('')
  const [search, setSearch] = useState('')
  const [beta, setBeta] = useState(0.8)
  const [iterations, setIterations] = useState(8)
  const [hops, setHops] = useState(1)
  const [step, setStep] = useState(0)
  const [loading, setLoading] = useState(true)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')

  const loadGraph = useCallback(async (id: string, depth = hops) => {
    const response = await fetch(`${API}/api/graph?paper_id=${encodeURIComponent(id)}&hops=${depth}`)
    if (!response.ok) throw new Error('Could not load that paper’s graph neighborhood.')
    const payload = await response.json() as GraphPayload
    setGraph(payload)
    setInference(null)
    setStep(0)
  }, [hops])

  const runInference = useCallback(async (id: string, strength = beta, count = iterations) => {
    setWorking(true)
    try {
      const response = await fetch(`${API}/api/infer`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paper_id: id, beta: strength, iterations: count }),
      })
      if (!response.ok) throw new Error('Inference could not be completed.')
      const result = await response.json() as Inference
      setInference(result)
      setStep(result.trace.length)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Something went wrong while running inference.')
    } finally { setWorking(false) }
  }, [beta, iterations])

  useEffect(() => {
    let alive = true
    fetch(`${API}/api/state`).then(async response => {
      if (!response.ok) throw new Error('The API could not load Cora. Start the backend and make sure the Cora files are available.')
      return await response.json() as AppState
    }).then(async result => {
      if (!alive) return
      setState(result)
      setPaperId(result.default_paper_id)
      const graphResponse = await fetch(`${API}/api/graph?paper_id=${encodeURIComponent(result.default_paper_id)}&hops=1`)
      if (!graphResponse.ok) throw new Error('Cora loaded, but its graph view could not be created.')
      setGraph(await graphResponse.json() as GraphPayload)
    }).catch(cause => setError(cause instanceof Error ? cause.message : 'Could not connect to the backend.'))
      .finally(() => { if (alive) setLoading(false) })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    if (!graph || !graphElement.current) return
    cyRef.current?.destroy()
    const topicIndex = new Map((state?.topics ?? []).map((topic, index) => [topic, index]))
    const elements: ElementDefinition[] = [
      ...graph.nodes.map(node => ({ data: { id: node.id, topic: node.topic, confidence: node.confidence, known: node.is_training_label, center: node.is_center, label: node.is_training_label ? node.known_topic : node.topic } })),
      ...graph.edges.map(edge => ({ data: { id: `${edge.source}-${edge.target}`, source: edge.source, target: edge.target } })),
    ]
    const cy = cytoscape({
      container: graphElement.current, elements,
      style: [
        { selector: 'node', style: { 'background-color': (ele: any) => palette[topicIndex.get(ele.data('topic')) ?? 0], 'label': 'data(id)', 'color': '#d8dfd4', 'font-size': 9, 'text-valign': 'bottom', 'text-margin-y': 6, 'width': 13, 'height': 13, 'border-width': 1, 'border-color': '#152019', 'text-outline-color': '#101411', 'text-outline-width': 2 } },
        { selector: 'node[?center]', style: { 'width': 23, 'height': 23, 'border-width': 3, 'border-color': '#f3f7ed', 'font-size': 11, 'font-weight': 700 } },
        { selector: 'node[?known]', style: { 'border-width': 2, 'border-color': '#f3efbc', 'shape': 'diamond' } },
        { selector: 'edge', style: { 'width': 1, 'line-color': '#536159', 'opacity': 0.52, 'curve-style': 'bezier' } },
        { selector: '.selected-neighbor', style: { 'line-color': '#c3ef5b', 'width': 2.5, 'opacity': 1 } },
      ],
      layout: { name: 'cose', animate: false, fit: true, padding: 34, nodeRepulsion: () => 5000, idealEdgeLength: () => 55 },
      minZoom: 0.25, maxZoom: 3,
    })
    cy.on('tap', 'node', event => {
      const id = String(event.target.id())
      setPaperId(id)
      setError('')
      void loadGraph(id)
    })
    cyRef.current = cy
    return () => { cy.destroy(); cyRef.current = null }
  }, [graph, state, loadGraph])

  useEffect(() => {
    const cy = cyRef.current
    if (!cy || !inference) return
    cy.edges().removeClass('selected-neighbor')
    const localNeighbors = new Set(inference.neighbors.map(item => item.paper_id))
    cy.edges().forEach(edge => {
      if (edge.source().id() === paperId && localNeighbors.has(edge.target().id()) || edge.target().id() === paperId && localNeighbors.has(edge.source().id())) edge.addClass('selected-neighbor')
    })
  }, [inference, paperId])

  const visibleProbabilities = useMemo(() => {
    if (!state || !inference) return []
    const values = step > 0 ? inference.trace[Math.min(step, inference.trace.length) - 1]?.probabilities : inference.text_probabilities
    return state.topics.map((topic, index) => ({ topic, probability: values?.[index] ?? 0, color: palette[index % palette.length] })).sort((a, b) => b.probability - a.probability)
  }, [state, inference, step])

  async function choosePaper(id: string) {
    setPaperId(id); setError('')
    try { await loadGraph(id) } catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not load paper.') }
  }

  async function findPaper() {
    const query = search.trim()
    if (!query) return
    try {
      const response = await fetch(`${API}/api/papers/search?q=${encodeURIComponent(query)}`)
      const body = await response.json() as { papers: { paper_id: string }[] }
      if (body.papers.length) await choosePaper(body.papers[0].paper_id)
      else setError('No paper ID matched that search. Try an ID from the Cora dataset.')
    } catch { setError('Search failed. Check that the backend is running.') }
  }

  const active = inference && step > 0 ? inference.trace[Math.min(step, inference.trace.length) - 1] : undefined
  const top = visibleProbabilities[0]
  const textTop = state && inference ? state.topics[inference.text_probabilities.indexOf(Math.max(...inference.text_probabilities))] : ''

  return <main className="app-shell">
    <header className="topbar">
      <a className="brand" href="#top"><span className="brand-mark">◉</span><span>CORA<span className="brand-light"> / GRAPH LAB</span></span></a>
      <div className="topbar-right"><span className="live-dot" /> {state ? 'MODEL READY' : 'CONNECTING'} <span className="topbar-sep">/</span> V1.0</div>
    </header>

    <section className="intro" id="top">
      <div className="eyebrow"><span className="eyebrow-line" /> INTERACTIVE MODEL EXPLORER</div>
      <h1>How does a graph<br /><em>change what we know?</em></h1>
      <p className="intro-copy">Explore how words and citation relationships work together to infer a research paper’s topic.</p>
    </section>

    {error && <div className="error-banner"><span>!</span><div><strong>Couldn’t connect to the Cora model</strong><p>{error}</p><small>Backend: <code>{API || 'same origin /api'}</code></small></div><button onClick={() => window.location.reload()}>RETRY</button></div>}

    {loading ? <div className="loading-card"><span className="spinner" /> Loading Cora and fitting the text baseline…</div> : state && <>
      <section className="stats-strip">
        <div className="stat-item"><span className="stat-value">{state.paper_count.toLocaleString()}</span><span className="stat-label">PAPERS / NODES</span></div>
        <div className="stat-item"><span className="stat-value">{state.edge_count.toLocaleString()}</span><span className="stat-label">CITATIONS / EDGES</span></div>
        <div className="stat-item"><span className="stat-value">{state.topics.length}</span><span className="stat-label">RESEARCH TOPICS</span></div>
        <div className="stat-model"><span className="stat-label">{state.model_reused ? 'SAVED MODEL LOADED' : 'MODEL TRAINED AT STARTUP'}</span><strong>Text evidence <b>+</b> Pairwise MRF</strong><span className="artifact-path">{state.model_artifact}</span></div>
      </section>

      <section className="workspace">
        <div className="graph-card">
          <div className="card-heading graph-heading">
            <div><span className="section-index">01 / GRAPH</span><h2>Citation neighborhood</h2></div>
            <div className="graph-tools"><label>RADIUS <select value={hops} onChange={async e => { const value = Number(e.target.value); setHops(value); try { await loadGraph(paperId, value) } catch { setError('Could not update neighborhood.') } }}><option value={1}>1 hop</option><option value={2}>2 hops</option></select></label><button className="icon-button" title="Fit graph" onClick={() => cyRef.current?.fit(undefined, 40)}>FIT</button></div>
          </div>
          <div className="graph-canvas-wrap"><div ref={graphElement} className="graph-canvas" />{graph?.truncated && <span className="graph-limit">Showing a readable sample of this neighborhood</span>}{!graph?.nodes.length && <div className="graph-placeholder">Loading graph…</div>}</div>
          <div className="graph-legend"><span><i className="legend-dot" /> Predicted topic</span><span><i className="legend-diamond" /> Known training label</span><span><i className="legend-ring" /> Selected paper</span><span className="graph-instruction">Select any node to inspect it</span></div>
        </div>

        <aside className="side-column">
          <section className="control-card">
            <div className="card-heading"><div><span className="section-index">02 / EXPERIMENT</span><h2>Set the evidence</h2></div></div>
            <label className="field-label" htmlFor="paper-search">PAPER ID</label>
            <div className="search-control"><input id="paper-search" value={search} onChange={e => setSearch(e.target.value)} onKeyDown={e => e.key === 'Enter' && void findPaper()} placeholder={`Selected: ${paperId || '—'}`} /><button onClick={() => void findPaper()} aria-label="Search paper">↵</button></div>
            <p className="helper-text">Cora provides paper IDs and word features, not paper titles.</p>
            <div className="control-divider" />
            <div className="slider-heading"><label htmlFor="beta">CITATION INFLUENCE</label><strong>{beta.toFixed(1)}</strong></div>
            <input id="beta" className="range-input" type="range" min="0" max="2" step="0.1" value={beta} onChange={e => setBeta(Number(e.target.value))} />
            <div className="range-labels"><span>WORDS LEAD</span><span>NEIGHBORS LEAD</span></div>
            <p className="helper-text">Higher values make matching topics across citations more likely.</p>
            <div className="slider-heading iterations-heading"><label htmlFor="iterations">MESSAGE ROUNDS</label><strong>{iterations}</strong></div>
            <input id="iterations" className="range-input" type="range" min="1" max="20" step="1" value={iterations} onChange={e => setIterations(Number(e.target.value))} />
            <button className="run-button" disabled={working || !paperId} onClick={() => void runInference(paperId)}>{working ? <><span className="button-spinner" /> PASSING MESSAGES…</> : <>RUN INFERENCE <span>→</span></>}</button>
            <div className="model-note"><span className="model-note-icon">i</span><p><strong>What runs?</strong> Logistic regression estimates topics from words. Loopy belief propagation sends topic probabilities across citation links.</p></div>
          </section>

          <section className="result-card">
            <div className="card-heading result-heading"><div><span className="section-index">03 / PREDICTION</span><h2>Topic belief</h2></div><span className={`state-pill ${inference ? 'computed' : ''}`}>{inference ? `STEP ${step}/${iterations}` : 'AWAITING RUN'}</span></div>
            {!inference ? <div className="empty-result"><span className="empty-mark">↗</span><p>Run inference to see how connected papers shift this paper’s topic probabilities.</p></div> : <>
              <div className="prediction-summary"><div><span className="small-label">TOP PREDICTION · {step === 0 ? 'WORDS ONLY' : 'WORDS + GRAPH'}</span><strong style={{ color: top?.color }}>{active?.predicted_topic ?? textTop}</strong><span className="baseline-chip">TEXT BASELINE: {textTop}</span></div><div className="prediction-score">{Math.round((top?.probability ?? 0) * 100)}<small>%</small></div></div>
              <div className="probability-list">{visibleProbabilities.map(item => <div className="prob-row" key={item.topic}><div className="prob-label"><span><i style={{ background: item.color }} />{item.topic}</span><b>{(item.probability * 100).toFixed(1)}%</b></div><div className="prob-track"><span style={{ width: `${item.probability * 100}%`, background: item.color }} /></div></div>)}</div>
              <div className="neighbor-evidence"><div className="neighbor-title"><span>CONNECTED PAPER EVIDENCE</span><small>WORD-BASED STARTING BELIEFS</small></div>{inference.neighbors.slice(0, 4).map(neighbor => <div className="neighbor-row" key={neighbor.paper_id}><span className="neighbor-id">{neighbor.paper_id}</span><span className="neighbor-topic">{neighbor.predicted_topic}</span><b>{(Math.max(...neighbor.probabilities) * 100).toFixed(0)}%</b></div>)}<p>Belief propagation passes messages along these links, then updates the selected paper.</p></div>
              <div className="step-control"><button disabled={step <= 0} onClick={() => setStep(Math.max(0, step - 1))}>←</button><input aria-label="Inference step" type="range" min="0" max={inference.trace.length} value={step} onChange={e => setStep(Number(e.target.value))} /><button disabled={step >= inference.trace.length} onClick={() => setStep(Math.min(inference.trace.length, step + 1))}>→</button></div>
              <div className="step-caption"><span>TEXT ONLY</span><span>{step === 0 ? 'BEFORE MESSAGES' : `AFTER ${step} MESSAGE ROUND${step === 1 ? '' : 'S'}`}</span></div>
              {inference.known_topic && <div className={`truth-note ${inference.predicted_topic === inference.known_topic ? 'truth-correct' : ''}`}><span>HELD-OUT ANSWER</span><strong>{inference.known_topic}</strong><small>{inference.predicted_topic === inference.known_topic ? 'Prediction matches the known topic' : 'Prediction differs from the known topic'}</small></div>}
            </>}
          </section>
        </aside>
      </section>

      <section className="learning-row">
        <div className="learning-copy"><span className="section-index">THE MODEL, IN 30 SECONDS</span><h2>Evidence travels<br />along the edges.</h2><p>Each paper starts with a belief based on its word features. Its neighbors send messages about their likely topics. The model combines those messages and updates its belief, round by round.</p></div>
        <div className="factor-flow"><div className="flow-node"><small>PAPER A</small><strong>Topic?</strong><span>Word evidence</span></div><div className="flow-link"><i /><span>message</span><i /></div><div className="flow-factor">PAIR<br />FACTOR</div><div className="flow-link"><i /><span>message</span><i /></div><div className="flow-node flow-node-alt"><small>PAPER B</small><strong>Topic?</strong><span>Word evidence</span></div></div>
      </section>

      <section className="evaluation-row"><div><span className="section-index">HELD-OUT PERFORMANCE</span><h2>Does the graph help?</h2><p>Text baseline uses words only. MRF test score updates when you run inference.</p></div><div className="metric-pair"><div className="metric-box"><span>TEXT · VALIDATION</span><strong>{(state.metrics.text_validation_accuracy * 100).toFixed(1)}<small>%</small></strong></div><div className="metric-box"><span>TEXT · TEST</span><strong>{(state.metrics.text_test_accuracy * 100).toFixed(1)}<small>%</small></strong></div><div className="metric-box graph-metric"><span>MRF · TEST</span><strong>{inference ? <>{(inference.graph_test_accuracy * 100).toFixed(1)}<small>%</small></> : '—'}</strong></div></div></section>
    </>}

    <footer><span>CORA GRAPH LAB <i>·</i> LEARNING PROTOTYPE</span><span>PAIRWISE POTTS MRF <i>·</i> LOOPY BELIEF PROPAGATION</span></footer>
  </main>
}

export default App
