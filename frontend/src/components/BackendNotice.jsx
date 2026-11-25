/**
 * Visible notice when the API is serving the rule-based fallback instead of the CNN.
 * The backend reports `model_backend` on /api/health and on every /api/predict response;
 * "rules" means the CNN failed to load (or was switched off), so verdicts come from the
 * Milestone 2 threshold rules and use the legacy 8-label taxonomy.
 */
export default function BackendNotice({ backend, version, where = 'health' }) {
  if (backend !== 'rules') return null
  return (
    <div className="backend-notice" role="status" aria-live="polite" data-testid="backend-notice">
      <strong>Rule-based fallback active.</strong>{' '}
      {where === 'result'
        ? 'This diagnosis came from the threshold rules, not the trained CNN.'
        : 'The API is serving the threshold rules, not the trained CNN.'}
      {version ? <> Model <code>{version}</code>.</> : null}{' '}
      Verdicts are coarser and confidence is not calibrated; treat them as a screening aid.
    </div>
  )
}
