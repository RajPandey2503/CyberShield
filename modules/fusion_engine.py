import numpy as np

class FusionEngine:
    """
    Patent-backed Multi-Modal Authenticity Scoring Engine.
    Supports two fusion modes:
      - 'adaptive' : Confidence-aware dynamic weights (patent formula)
      - 'fixed'    : Static weights, default for single-modality inputs
    """

    FIXED_WEIGHTS = {'phishing': 0.55, 'deepfake': 0.45}

    THREAT_LEVELS = [
        (80, 'CRITICAL', '🔴', 'Immediate threat. Do not proceed.'),
        (60, 'HIGH',     '🟠', 'Strong indicators of malicious content.'),
        (40, 'MEDIUM',   '🟡', 'Suspicious. Exercise caution.'),
        (20, 'LOW',      '🟢', 'Minor anomalies detected.'),
        (0,  'SAFE',     '✅', 'No significant threats detected.'),
    ]

    def _confidence_phishing(self, prob: float) -> float:
        """Probability sharpness — how far from 0.5 (uncertain)."""
        return abs(prob - 0.5) * 2.0

    def _confidence_deepfake(self, prob: float) -> float:
        """Entropy-based confidence — low entropy = high confidence."""
        p = np.clip(prob, 1e-7, 1 - 1e-7)
        entropy = -(p * np.log2(p) + (1-p) * np.log2(1-p))
        return float(1.0 - entropy)  # entropy=0 → confidence=1

    def analyze(self,
                phishing_result: dict = None,
                deepfake_result:  dict = None,
                mode: str = 'adaptive') -> dict:

        scores, components = {}, {}

        if phishing_result:
            pp = phishing_result['confidence']  # raw prob [0,1]
            scores['phishing'] = phishing_result['risk_score']  # 0-100
            components['phishing'] = {
                'score':      phishing_result['risk_score'],
                'label':      phishing_result['label'],
                'confidence': round(pp, 4),
                'weight':     None  # filled below
            }

        if deepfake_result:
            pd_ = deepfake_result['confidence']  # raw prob [0,1]
            scores['deepfake'] = deepfake_result['risk_score']
            components['deepfake'] = {
                'score':      deepfake_result['risk_score'],
                'label':      deepfake_result['label'],
                'confidence': round(pd_, 4),
                'weight':     None
            }

        if not scores:
            return self._result(0.0, components, mode)

        # ── Single modality — always fixed ───────────────────
        if len(scores) == 1:
            key = list(scores.keys())[0]
            fused = scores[key]
            components[key]['weight'] = 1.0
            return self._result(fused, components, 'fixed')

        # ── Both modalities ───────────────────────────────────
        pp_conf = self._confidence_phishing(
            phishing_result['confidence'])
        pd_conf = self._confidence_deepfake(
            deepfake_result['confidence'])

        if mode == 'adaptive' and (pp_conf + pd_conf) > 0:
            # Patent formula: confidence-aware adaptive weights
            wp = pp_conf / (pp_conf + pd_conf)
            wd = pd_conf / (pp_conf + pd_conf)
        else:
            # Fixed weights fallback
            wp = self.FIXED_WEIGHTS['phishing']
            wd = self.FIXED_WEIGHTS['deepfake']
            mode = 'fixed'

        fused = wp * scores['phishing'] + wd * scores['deepfake']
        components['phishing']['weight'] = round(wp, 4)
        components['deepfake']['weight'] = round(wd, 4)

        return self._result(fused, components, mode)

    def _result(self, fused: float, components: dict, mode: str) -> dict:
        fused = round(float(fused), 1)

        threat_label, threat_icon, threat_msg = 'SAFE', '✅', 'No threats.'
        for threshold, label, icon, msg in self.THREAT_LEVELS:
            if fused >= threshold:
                threat_label, threat_icon, threat_msg = label, icon, msg
                break

        return {
            'fused_score':    fused,
            'threat_level':   threat_label,
            'threat_icon':    threat_icon,
            'threat_message': threat_msg,
            'fusion_mode':    mode,
            'components':     components,
            'recommendation': self._recommend(threat_label)
        }

    def _recommend(self, level: str) -> str:
        return {
            'CRITICAL': 'Block immediately. Report to security team.',
            'HIGH':     'Do not interact. Flag for review.',
            'MEDIUM':   'Verify through official channels before proceeding.',
            'LOW':      'Proceed with caution. Monitor activity.',
            'SAFE':     'Content appears safe. Normal precautions apply.'
        }.get(level, 'Unknown')