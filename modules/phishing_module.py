import re
import joblib
import numpy as np
import tldextract
import urllib.parse
from lime.lime_tabular import LimeTabularExplainer

SUSPICIOUS_KEYWORDS = [
    'login', 'verify', 'update', 'secure', 'account', 'banking',
    'confirm', 'password', 'credential', 'signin', 'wallet', 'alert'
]

SHORTENERS = [
    'bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly', 'is.gd',
    'buff.ly', 'adf.ly', 'tiny.cc', 'shorte.st'
]

HIGH_RANK_DOMAINS = [
    'google.com', 'youtube.com', 'facebook.com', 'amazon.com',
    'wikipedia.org', 'twitter.com', 'instagram.com', 'linkedin.com',
    'microsoft.com', 'apple.com', 'github.com', 'stackoverflow.com',
    'reddit.com', 'netflix.com', 'yahoo.com', 'whatsapp.com',
    'zoom.us', 'dropbox.com', 'adobe.com', 'paypal.com',
    'flipkart.com', 'indiamart.com', 'irctc.co.in', 'sbi.co.in',
    'lpu.in', 'gov.in', 'nic.in', 'ac.in', 'edu.in',
    'cloudflare.com', 'office.com', 'live.com', 'outlook.com',
    'gmail.com', 'drive.google.com', 'maps.google.com',
]

MED_RANK_DOMAINS = [
    'blogspot.com', 'wordpress.com', 'medium.com', 'quora.com',
    'tumblr.com', 'wix.com', 'shopify.com', 'ebay.com',
    'squarespace.com', 'weebly.com',
]


class PhishingDetector:
    def __init__(self, model_path='models/phishing_model.pkl'):
        data = joblib.load(model_path)
        self.model      = data['model']
        self.features   = data['features']
        self.threshold  = data.get('threshold', 0.5)
        self._explainer = None

    def _estimate_page_rank(self, hostname: str) -> float:
        """
        Estimate page rank matching training data scale (0-10).
        Legitimate sites had rank ~4-8, phishing sites had rank 0-2.
        Returns normalized value matching training distribution.
        """
        hostname = hostname.lower().replace('www.', '')

        for domain in HIGH_RANK_DOMAINS:
            if hostname == domain or hostname.endswith('.' + domain):
                return 0.8

        for domain in MED_RANK_DOMAINS:
            if hostname == domain or hostname.endswith('.' + domain):
                return 0.5

        ext = tldextract.extract(hostname)
        if ext.suffix in ['gov', 'edu', 'mil', 'int']:
            return 0.4

        return 0.0

    def extract_features(self, url: str) -> np.ndarray:
        parsed   = urllib.parse.urlparse(url)
        ext      = tldextract.extract(url)
        hostname = parsed.netloc.lower()
        path     = parsed.path.lower()
        full     = url.lower()

        def norm(val, lo, hi):
            return (val - lo) / (hi - lo + 1e-7)

        feats = {
            'length_url':         norm(len(url), 0, 500),
            'ip':                 1 if re.match(
                                      r'^\d+\.\d+\.\d+\.\d+',
                                      hostname) else 0,
            'https_token':        1 if 'https' in hostname else 0,
            'nb_subdomains':      norm(
                                      len(ext.subdomain.split('.'))
                                      if ext.subdomain else 0, 0, 10),
            'nb_at':              norm(url.count('@'), 0, 5),
            'phish_hints':        norm(
                                      sum(kw in full
                                          for kw in SUSPICIOUS_KEYWORDS),
                                      0, 10),
            'shortening_service': 1 if any(
                                      s in hostname
                                      for s in SHORTENERS) else 0,
            'nb_slash':           norm(path.count('/'), 0, 20),
            'punycode':           1 if 'xn--' in hostname else 0,
            'domain_in_title':    0,
            'nb_dots':            norm(url.count('.'), 0, 10),
            'prefix_suffix':      1 if '-' in (ext.domain or '') else 0,
            'suspecious_tld':     1 if ext.suffix in [
                                      'tk', 'ml', 'ga', 'cf', 'gq',
                                      'xyz', 'top', 'work', 'click',
                                      'loan', 'win', 'stream'] else 0,
            'statistical_report': 0,
            'page_rank':          self._estimate_page_rank(hostname),
        }

        return np.array([feats[f] for f in self.features])

    def predict(self, url: str) -> dict:
        features = self.extract_features(url)
        prob     = self.model.predict_proba([features])[0][1]
        label    = 'phishing' if prob >= self.threshold else 'legitimate'

        return {
            'url':        url,
            'label':      label,
            'confidence': round(float(prob), 4),
            'risk_score': round(float(prob) * 100, 1),
            'features':   dict(zip(self.features,
                               features.tolist())),
            'threshold':  self.threshold
        }

    def explain(self, url: str, num_features: int = 8) -> dict:
        if self._explainer is None:
            dummy = np.zeros((100, len(self.features)))
            self._explainer = LimeTabularExplainer(
                dummy,
                feature_names=self.features,
                class_names=['legitimate', 'phishing'],
                mode='classification',
                discretize_continuous=False
            )

        features = self.extract_features(url)
        exp = self._explainer.explain_instance(
            features,
            self.model.predict_proba,
            num_features=num_features
        )

        explanation = {
            'top_features': [
                {
                    'feature':   f,
                    'weight':    round(w, 4),
                    'direction': 'phishing' if w > 0 else 'legitimate'
                }
                for f, w in exp.as_list()
            ],
            'local_pred_prob': round(exp.local_pred[0], 4)
        }
        return explanation