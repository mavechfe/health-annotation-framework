"""
Health Data Annotation Framework
=================================
A framework for annotating and classifying clinical text data to support
AI training pipelines. Implements NLP pre-classification, annotation task
management, and inter-annotator agreement metrics.

Author: Mariana Fernandes
"""

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATEGORIES = [
    "diagnosis",
    "treatment",
    "symptom",
    "medication",
    "procedure",
    "lab_result",
    "patient_history",
]

ANNOTATOR_NAMES = [
    "annotator_A",
    "annotator_B",
    "annotator_C",
]

KAPPA_INTERPRETATION = [
    (0.00, "Poor"),
    (0.20, "Slight"),
    (0.40, "Fair"),
    (0.60, "Moderate"),
    (0.80, "Substantial"),
    (1.01, "Almost Perfect"),
]

# ---------------------------------------------------------------------------
# Keyword dictionaries for rule-based pre-classification
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "diagnosis": [
        "diagnosis", "diagnosed", "assessment", "impression", "consistent with",
        "malocclusion", "periodontitis", "osteoarthritis", "pneumonia", "diabetes",
        "hypothyroidism", "COPD", "CKD", "heart failure", "carcinoma",
        "pulpitis", "disease activity", "disorder",
    ],
    "treatment": [
        "treatment plan", "recommend", "counseling", "lifestyle modification",
        "follow-up", "target", "management", "initiated therapy", "plan to",
        "dietary", "weaned", "discharged", "goal", "care plan",
        "fixed appliances", "estimated duration", "healing period",
    ],
    "symptom": [
        "patient reports", "patient presents", "complains", "pain", "fatigue",
        "weight loss", "night sweats", "stiffness", "swelling", "clicking",
        "burning sensation", "shortness of breath", "headache", "crepitus",
        "bleeding on probing",
    ],
    "medication": [
        "mg daily", "mg bid", "mcg", "started on", "titrate", "nebulized",
        "metformin", "lisinopril", "atorvastatin", "levothyroxine", "azithromycin",
        "ceftriaxone", "methylprednisolone", "amoxicillin", "empagliflozin",
        "lidocaine", "epinephrine", "naocl", "chlorhexidine", "albuterol",
        "ipratropium", "methotrexate", "folic acid",
    ],
    "procedure": [
        "performed", "extraction", "root canal", "biopsy", "polypectomy",
        "colonoscopy", "implant placement", "cemented", "restoration placed",
        "scaling and root planing", "instrumented", "sutures", "flap raised",
        "crown cemented", "sealants", "fluoride varnish",
    ],
    "lab_result": [
        "results", "mg/dl", "g/dl", "x10^9", "mmhg", "ml/min",
        "hba1c", "wbc", "rbc", "hemoglobin", "hematocrit", "platelets",
        "cholesterol", "ldl", "hdl", "triglycerides", "tsh", "egfr",
        "x-ray", "mri", "ct scan", "radiograph", "echocardiogram",
        "urinalysis", "abg", "spo2", "ejection fraction",
    ],
    "patient_history": [
        "family history", "past medical history", "surgical history",
        "allergies", "non-smoker", "social history", "history of",
        "current medications", "presenting for", "year-old", "bmi",
        "last menstrual period", "exercises",
    ],
}

# Regex patterns for additional signal
CATEGORY_PATTERNS: dict[str, list[str]] = {
    "diagnosis": [
        r"(?i)diagnos[ie]s?:?\s",
        r"(?i)assessment:?\s",
        r"(?i)impression:?\s",
        r"(?i)consistent with\s",
        r"(?i)class\s+[IV]+\s+division",
    ],
    "treatment": [
        r"(?i)treatment plan:?\s",
        r"(?i)recommend\w*\s",
        r"(?i)follow[\s-]up\s+in\s+\d+",
        r"(?i)target\s+\w+\s*[<>]",
        r"(?i)discharged?\s+in\s+stable",
    ],
    "symptom": [
        r"(?i)patient\s+(reports?|presents?|complains?)",
        r"(?i)rated?\s+\d+/10",
        r"(?i)worsening?\s+with",
        r"(?i)lasting\s+\d+\s+(minutes?|hours?|days?|weeks?|months?)",
    ],
    "medication": [
        r"(?i)\d+\s*mg\s*(daily|bid|tid|qid|qd|q\d+h)",
        r"(?i)\d+\s*mcg\s*(daily|bid|tid|qid)",
        r"(?i)started\s+on\s+\w+\s+\d+",
        r"(?i)initiated\s+\w+\s+\d+",
    ],
    "procedure": [
        r"(?i)(performed|placed|removed|cemented)\s+(on|at|in|under)",
        r"(?i)under\s+local\s+anesthesia",
        r"(?i)specimen\s+sent\s+for",
        r"(?i)sutures?\s*(placed|closed)",
    ],
    "lab_result": [
        r"(?i)\d+\.?\d*\s*(mg/d[lL]|g/d[lL]|mEq/L|mIU/L|ng/dL|pg/mL|%)",
        r"(?i)(x-ray|mri|ct\s+scan|radiograph|echocardiogram)\s*(report|findings)?:?",
        r"(?i)(results|panel|findings):?\s",
    ],
    "patient_history": [
        r"(?i)family\s+history\s+(significant|of|includes)",
        r"(?i)past\s+(medical|surgical)\s+history",
        r"(?i)allergies?:?\s",
        r"(?i)\d{2,3}-year-old\s+(male|female)",
    ],
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AnnotationTask:
    """Represents a single annotation task assigned to annotators."""

    task_id: str
    text: str
    source_type: str
    specialty: str
    pre_classification: str
    confidence_score: float
    assigned_annotators: list[str] = field(default_factory=list)
    annotations: dict[str, str] = field(default_factory=dict)
    adjudicated_label: Optional[str] = None
    is_disagreement: bool = False

    def to_dict(self) -> dict:
        """Serialize task to dictionary."""
        return {
            "task_id": self.task_id,
            "text": self.text[:120] + ("..." if len(self.text) > 120 else ""),
            "source_type": self.source_type,
            "specialty": self.specialty,
            "pre_classification": self.pre_classification,
            "confidence_score": round(self.confidence_score, 3),
            "assigned_annotators": self.assigned_annotators,
            "annotations": self.annotations,
            "adjudicated_label": self.adjudicated_label,
            "is_disagreement": self.is_disagreement,
        }


# ---------------------------------------------------------------------------
# NLP Pre-Classifier
# ---------------------------------------------------------------------------

class NLPPreClassifier:
    """
    Hybrid pre-classifier combining rule-based keyword/regex matching
    with TF-IDF cosine similarity for clinical text categorization.
    """

    def __init__(self) -> None:
        self._tfidf_vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._category_vectors: Optional[np.ndarray] = None
        self._fit_tfidf()

    # -- private helpers --------------------------------------------------

    def _fit_tfidf(self) -> None:
        """Build TF-IDF vectors from category keyword documents."""
        category_docs = [
            " ".join(CATEGORY_KEYWORDS[cat]) for cat in CATEGORIES
        ]
        tfidf_matrix = self._tfidf_vectorizer.fit_transform(category_docs)
        self._category_vectors = tfidf_matrix

    def _keyword_scores(self, text: str) -> dict[str, float]:
        """Score text against each category using keyword matching."""
        text_lower = text.lower()
        scores: dict[str, float] = {}
        for category in CATEGORIES:
            hits = sum(
                1 for kw in CATEGORY_KEYWORDS[category]
                if kw.lower() in text_lower
            )
            scores[category] = hits / max(len(CATEGORY_KEYWORDS[category]), 1)
        return scores

    def _regex_scores(self, text: str) -> dict[str, float]:
        """Score text against each category using regex patterns."""
        scores: dict[str, float] = {}
        for category in CATEGORIES:
            patterns = CATEGORY_PATTERNS[category]
            hits = sum(1 for p in patterns if re.search(p, text))
            scores[category] = hits / max(len(patterns), 1)
        return scores

    def _tfidf_scores(self, text: str) -> dict[str, float]:
        """Score text using TF-IDF cosine similarity."""
        text_vector = self._tfidf_vectorizer.transform([text])
        similarities = cosine_similarity(text_vector, self._category_vectors)[0]
        return {cat: float(sim) for cat, sim in zip(CATEGORIES, similarities)}

    # -- public API -------------------------------------------------------

    def classify(
        self,
        text: str,
        keyword_weight: float = 0.35,
        regex_weight: float = 0.30,
        tfidf_weight: float = 0.35,
    ) -> tuple[str, float, dict[str, float]]:
        """
        Classify a clinical text snippet into one of the annotation categories.

        Parameters
        ----------
        text : str
            The clinical text to classify.
        keyword_weight : float
            Weight for keyword-matching score component.
        regex_weight : float
            Weight for regex-matching score component.
        tfidf_weight : float
            Weight for TF-IDF cosine similarity component.

        Returns
        -------
        tuple[str, float, dict[str, float]]
            (predicted_category, confidence_score, all_category_scores)
        """
        kw = self._keyword_scores(text)
        rx = self._regex_scores(text)
        tf = self._tfidf_scores(text)

        combined: dict[str, float] = {}
        for cat in CATEGORIES:
            combined[cat] = (
                keyword_weight * kw[cat]
                + regex_weight * rx[cat]
                + tfidf_weight * tf[cat]
            )

        best_category = max(combined, key=combined.get)  # type: ignore[arg-type]
        confidence = combined[best_category]

        # Normalize confidence to 0-1 range
        max_possible = max(combined.values())
        if max_possible > 0:
            confidence = confidence / (max_possible + 0.01)  # prevent division instability
        else:
            confidence = 0.0

        return best_category, round(confidence, 4), {
            k: round(v, 4) for k, v in combined.items()
        }


# ---------------------------------------------------------------------------
# Quality Metrics
# ---------------------------------------------------------------------------

class QualityMetrics:
    """
    Calculates inter-annotator agreement and annotation quality metrics.
    Supports Cohen's Kappa (2 annotators) and Fleiss' Kappa (3+ annotators).
    """

    @staticmethod
    def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
        """
        Calculate Cohen's Kappa for two annotators.

        Parameters
        ----------
        labels_a : list[str]
            Category labels from annotator A.
        labels_b : list[str]
            Category labels from annotator B.

        Returns
        -------
        float
            Cohen's Kappa statistic.
        """
        assert len(labels_a) == len(labels_b), "Label lists must be same length."

        n = len(labels_a)
        all_labels = sorted(set(labels_a) | set(labels_b))

        # Observed agreement
        observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

        # Expected agreement by chance
        expected = 0.0
        for label in all_labels:
            p_a = labels_a.count(label) / n
            p_b = labels_b.count(label) / n
            expected += p_a * p_b

        if expected == 1.0:
            return 1.0

        kappa = (observed - expected) / (1.0 - expected)
        return round(kappa, 4)

    @staticmethod
    def fleiss_kappa(annotation_matrix: np.ndarray) -> float:
        """
        Calculate Fleiss' Kappa for multiple annotators.

        Parameters
        ----------
        annotation_matrix : np.ndarray
            Matrix of shape (n_items, n_categories) where each cell contains
            the number of annotators who assigned that category to that item.

        Returns
        -------
        float
            Fleiss' Kappa statistic.
        """
        n_items, n_categories = annotation_matrix.shape
        n_annotators = int(annotation_matrix[0].sum())

        # Proportion of assignments to each category
        p_j = annotation_matrix.sum(axis=0) / (n_items * n_annotators)

        # Extent of agreement per item
        P_i = (
            (annotation_matrix ** 2).sum(axis=1) - n_annotators
        ) / (n_annotators * (n_annotators - 1))

        P_bar = P_i.mean()
        P_e = (p_j ** 2).sum()

        if P_e == 1.0:
            return 1.0

        kappa = (P_bar - P_e) / (1.0 - P_e)
        return round(float(kappa), 4)

    @staticmethod
    def interpret_kappa(kappa: float) -> str:
        """Return interpretation label for a kappa value."""
        for threshold, label in KAPPA_INTERPRETATION:
            if kappa < threshold:
                return label
        return "Almost Perfect"

    @staticmethod
    def pairwise_agreement_matrix(
        tasks: list[AnnotationTask],
        annotators: list[str],
    ) -> pd.DataFrame:
        """
        Build a pairwise Cohen's Kappa matrix for all annotator pairs.

        Returns
        -------
        pd.DataFrame
            Symmetric matrix of pairwise kappa values.
        """
        matrix = pd.DataFrame(
            np.ones((len(annotators), len(annotators))),
            index=annotators,
            columns=annotators,
        )

        for i, ann_a in enumerate(annotators):
            for j, ann_b in enumerate(annotators):
                if i >= j:
                    continue
                labels_a = []
                labels_b = []
                for task in tasks:
                    if ann_a in task.annotations and ann_b in task.annotations:
                        labels_a.append(task.annotations[ann_a])
                        labels_b.append(task.annotations[ann_b])
                if labels_a:
                    kappa = QualityMetrics.cohens_kappa(labels_a, labels_b)
                    matrix.loc[ann_a, ann_b] = kappa
                    matrix.loc[ann_b, ann_a] = kappa

        return matrix

    @staticmethod
    def build_fleiss_matrix(
        tasks: list[AnnotationTask],
        categories: list[str],
    ) -> np.ndarray:
        """
        Build the annotation matrix required by Fleiss' Kappa.

        Returns
        -------
        np.ndarray
            Shape (n_tasks, n_categories).
        """
        matrix = np.zeros((len(tasks), len(categories)), dtype=int)
        cat_index = {cat: idx for idx, cat in enumerate(categories)}

        for i, task in enumerate(tasks):
            for label in task.annotations.values():
                if label in cat_index:
                    matrix[i, cat_index[label]] += 1

        return matrix

    @staticmethod
    def annotator_performance(
        tasks: list[AnnotationTask],
        annotators: list[str],
    ) -> pd.DataFrame:
        """
        Calculate per-annotator performance metrics.

        Returns
        -------
        pd.DataFrame
            Columns: annotator, total_annotations, agreement_rate,
            avg_confidence_match.
        """
        records = []
        for annotator in annotators:
            total = 0
            agrees_with_majority = 0

            for task in tasks:
                if annotator not in task.annotations:
                    continue
                total += 1
                # Majority vote
                votes = list(task.annotations.values())
                from collections import Counter
                majority = Counter(votes).most_common(1)[0][0]
                if task.annotations[annotator] == majority:
                    agrees_with_majority += 1

            agreement_rate = agrees_with_majority / max(total, 1)
            records.append({
                "annotator": annotator,
                "total_annotations": total,
                "agreement_with_majority": agrees_with_majority,
                "agreement_rate": round(agreement_rate, 4),
            })

        return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Annotation Pipeline
# ---------------------------------------------------------------------------

class AnnotationPipeline:
    """
    Orchestrates the full annotation workflow: load data, pre-classify,
    assign annotators, simulate annotations, compute metrics, and export.
    """

    def __init__(
        self,
        data_path: str = "clinical_texts/sample_clinical_notes.json",
        seed: int = 42,
    ) -> None:
        self.data_path = Path(data_path)
        self.classifier = NLPPreClassifier()
        self.metrics = QualityMetrics()
        self.tasks: list[AnnotationTask] = []
        self.rng = random.Random(seed)
        np.random.seed(seed)

    def load_clinical_texts(self) -> list[dict]:
        """Load clinical text snippets from JSON file."""
        with open(self.data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} clinical text snippets.")
        return data

    def pre_classify(self, texts: list[dict]) -> list[AnnotationTask]:
        """Run NLP pre-classification on all texts."""
        tasks = []
        for item in texts:
            category, confidence, _ = self.classifier.classify(item["text"])
            task = AnnotationTask(
                task_id=item["id"],
                text=item["text"],
                source_type=item.get("source_type", "unknown"),
                specialty=item.get("specialty", "unknown"),
                pre_classification=category,
                confidence_score=confidence,
                assigned_annotators=list(ANNOTATOR_NAMES),
            )
            tasks.append(task)
        self.tasks = tasks
        print(f"Pre-classified {len(tasks)} texts.")
        return tasks

    def simulate_annotations(
        self,
        noise_level: float = 0.15,
    ) -> None:
        """
        Simulate annotator labels based on the pre-classification with
        controlled noise to model realistic human disagreement.

        Parameters
        ----------
        noise_level : float
            Probability that an annotator deviates from the pre-classification.
            Higher values simulate more disagreement.
        """
        for task in self.tasks:
            for annotator in task.assigned_annotators:
                if self.rng.random() < noise_level:
                    # Simulate disagreement: pick a different category
                    alternatives = [c for c in CATEGORIES if c != task.pre_classification]
                    task.annotations[annotator] = self.rng.choice(alternatives)
                else:
                    task.annotations[annotator] = task.pre_classification

        # Flag disagreements
        for task in self.tasks:
            labels = list(task.annotations.values())
            task.is_disagreement = len(set(labels)) > 1

        n_disagreements = sum(1 for t in self.tasks if t.is_disagreement)
        print(f"Simulated annotations. Disagreements: {n_disagreements}/{len(self.tasks)}")

    def adjudicate(self) -> None:
        """
        Resolve disagreements using majority vote adjudication.
        If no majority exists, defer to the NLP pre-classification.
        """
        from collections import Counter

        for task in self.tasks:
            if not task.is_disagreement:
                task.adjudicated_label = list(task.annotations.values())[0]
                continue

            votes = Counter(task.annotations.values())
            majority_label, majority_count = votes.most_common(1)[0]

            if majority_count > len(task.annotations) / 2:
                task.adjudicated_label = majority_label
            else:
                # No clear majority: fall back to NLP pre-classification
                task.adjudicated_label = task.pre_classification

        print("Adjudication complete.")

    def compute_metrics(self) -> dict:
        """Compute all quality metrics and return as a dictionary."""
        # Pairwise Cohen's Kappa
        kappa_matrix = self.metrics.pairwise_agreement_matrix(
            self.tasks, ANNOTATOR_NAMES
        )

        # Fleiss' Kappa
        fleiss_matrix = self.metrics.build_fleiss_matrix(self.tasks, CATEGORIES)
        fleiss_kappa = self.metrics.fleiss_kappa(fleiss_matrix)

        # Annotator performance
        performance = self.metrics.annotator_performance(
            self.tasks, ANNOTATOR_NAMES
        )

        # Category distribution
        from collections import Counter
        category_dist = Counter(
            t.adjudicated_label for t in self.tasks if t.adjudicated_label
        )

        # Disagreement stats
        n_disagreements = sum(1 for t in self.tasks if t.is_disagreement)

        # Average pairwise kappa
        kappa_values = []
        for i in range(len(ANNOTATOR_NAMES)):
            for j in range(i + 1, len(ANNOTATOR_NAMES)):
                kappa_values.append(
                    kappa_matrix.iloc[i, j]
                )
        avg_pairwise_kappa = float(np.mean(kappa_values))

        metrics_dict = {
            "total_tasks": len(self.tasks),
            "total_disagreements": n_disagreements,
            "disagreement_rate": round(n_disagreements / max(len(self.tasks), 1), 4),
            "fleiss_kappa": fleiss_kappa,
            "fleiss_kappa_interpretation": self.metrics.interpret_kappa(fleiss_kappa),
            "average_pairwise_cohens_kappa": round(avg_pairwise_kappa, 4),
            "pairwise_cohens_kappa": {
                f"{ANNOTATOR_NAMES[i]}_vs_{ANNOTATOR_NAMES[j]}": round(
                    kappa_matrix.iloc[i, j], 4
                )
                for i in range(len(ANNOTATOR_NAMES))
                for j in range(i + 1, len(ANNOTATOR_NAMES))
            },
            "category_distribution": dict(category_dist),
            "annotator_performance": performance.to_dict(orient="records"),
            "average_nlp_confidence": round(
                float(np.mean([t.confidence_score for t in self.tasks])), 4
            ),
        }

        print(f"Fleiss' Kappa: {fleiss_kappa} ({self.metrics.interpret_kappa(fleiss_kappa)})")
        print(f"Average Pairwise Cohen's Kappa: {round(avg_pairwise_kappa, 4)}")
        return metrics_dict

    def export_report(self, output_path: str = "sample_output/annotation_report.json") -> None:
        """Run the full pipeline and export results."""
        texts = self.load_clinical_texts()
        self.pre_classify(texts)
        self.simulate_annotations(noise_level=0.15)
        self.adjudicate()
        metrics = self.compute_metrics()

        report = {
            "metadata": {
                "framework": "Health Data Annotation Framework",
                "version": "1.0",
                "author": "Mariana Fernandes",
                "total_clinical_texts": len(self.tasks),
                "annotators": ANNOTATOR_NAMES,
                "categories": CATEGORIES,
            },
            "quality_metrics": metrics,
            "annotation_tasks": [task.to_dict() for task in self.tasks],
        }

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\nReport saved to {output_file}")
        return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the complete annotation pipeline."""
    pipeline = AnnotationPipeline(
        data_path="clinical_texts/sample_clinical_notes.json",
        seed=42,
    )
    pipeline.export_report("sample_output/annotation_report.json")


if __name__ == "__main__":
    main()
