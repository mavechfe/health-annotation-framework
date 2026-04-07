# Health Data Annotation Framework

A Python framework for annotating and classifying clinical text data, designed to support AI training pipelines in healthcare NLP. Built as a demonstration of health informatics competencies including clinical data understanding, annotation quality assurance, and NLP pre-classification.

## Overview

This framework implements a complete annotation workflow for clinical text data, from automated pre-classification through human annotation to quality assessment. It is designed to mirror real-world clinical NLP annotation projects used to train AI models for healthcare applications.

### Key Features

- **Annotation Taxonomy**: A structured classification system for clinical text spans covering diagnoses, treatments, symptoms, medications, procedures, lab results, and patient history.
- **NLP Pre-Classification**: Automated text classification using regex pattern matching, keyword dictionaries, and TF-IDF vectorization to generate initial category predictions with confidence scores.
- **Quality Metrics**: Inter-annotator agreement measurement using Cohen's Kappa (pairwise) and Fleiss' Kappa (multi-annotator), with automated disagreement flagging and adjudication workflows.
- **Annotation Simulation**: End-to-end simulation of an annotation pipeline including task assignment, annotation collection, agreement calculation, and adjudication.

## Architecture

```
health-annotation-framework/
├── annotation_framework.py       # Core framework: taxonomy, classifier, tasks, metrics
├── annotation_analytics.py       # Visualization and reporting
├── clinical_texts/
│   └── sample_clinical_notes.json  # 30+ realistic clinical text snippets
├── taxonomy/
│   └── annotation_guidelines.md    # Annotation guidelines for annotators
├── sample_output/
│   └── annotation_report.json      # Sample output with quality metrics
├── requirements.txt
└── README.md
```

## Annotation Taxonomy

The framework uses seven primary categories for clinical text classification:

| Category | Description | Example |
|---|---|---|
| `diagnosis` | Clinical diagnoses, conditions, diseases | "Type 2 diabetes mellitus" |
| `treatment` | Therapeutic interventions, care plans | "Initiated insulin therapy" |
| `symptom` | Patient-reported or observed symptoms | "Persistent dry cough for 2 weeks" |
| `medication` | Drug names, dosages, administration routes | "Metformin 500mg BID" |
| `procedure` | Surgical or clinical procedures performed | "Root canal therapy on tooth #19" |
| `lab_result` | Laboratory values, diagnostic test results | "HbA1c 7.2%, eGFR 68 mL/min" |
| `patient_history` | Past medical history, social history, family history | "Family history of coronary artery disease" |

## Workflow

```
1. Load Clinical Texts
        │
        v
2. NLP Pre-Classification (regex + keywords + TF-IDF)
        │
        v
3. Generate Annotation Tasks with confidence scores
        │
        v
4. Assign to Multiple Annotators (2-3 per task)
        │
        v
5. Simulate Annotator Labels (with controlled noise)
        │
        v
6. Calculate Inter-Annotator Agreement
   ├── Cohen's Kappa (pairwise)
   └── Fleiss' Kappa (multi-annotator)
        │
        v
7. Flag Disagreements for Adjudication
        │
        v
8. Generate Report (JSON + quality metrics)
```

## Quality Metrics

### Inter-Annotator Agreement

- **Cohen's Kappa**: Measures pairwise agreement between two annotators, correcting for chance agreement. Values range from -1 (complete disagreement) to 1 (perfect agreement).
- **Fleiss' Kappa**: Extends to multiple annotators, measuring the degree of agreement beyond what would be expected by chance alone.

### Interpretation Scale

| Kappa Value | Interpretation |
|---|---|
| < 0.00 | Poor agreement |
| 0.00 - 0.20 | Slight agreement |
| 0.21 - 0.40 | Fair agreement |
| 0.41 - 0.60 | Moderate agreement |
| 0.61 - 0.80 | Substantial agreement |
| 0.81 - 1.00 | Almost perfect agreement |

## Getting Started

### Installation

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### Running the Framework

```bash
# Run the full annotation pipeline
python annotation_framework.py

# Generate visualizations
python annotation_analytics.py
```

### Output

- `sample_output/annotation_report.json`: Full annotation results with quality metrics
- `sample_output/category_distribution.png`: Category distribution chart
- `sample_output/agreement_heatmap.png`: Inter-annotator agreement matrix
- `sample_output/annotator_performance.png`: Annotator comparison
- `sample_output/confidence_distribution.png`: NLP confidence scores
- `sample_output/disagreement_analysis.png`: Disagreement breakdown

## Clinical Text Sources

The sample dataset includes realistic clinical text snippets across multiple specialties:

- **General Medicine**: Progress notes, discharge summaries
- **Dentistry**: Periodontal assessments, restorative notes, oral surgery records
- **Radiology**: Imaging reports
- **Laboratory**: Lab result narratives
- **Emergency Medicine**: ED encounter notes

## Technical Notes

- The NLP pre-classifier uses a hybrid approach combining rule-based pattern matching with statistical methods (TF-IDF + cosine similarity) for robust initial classification.
- Annotator simulation includes configurable noise levels to model realistic human annotation variability.
- The framework is extensible: new categories, clinical domains, and quality metrics can be added through the modular class-based architecture.

## Author

**Mariana Fernandes** -- Health Informatics Analyst  
Background in clinical dentistry and data analytics, with expertise in bridging clinical domain knowledge and data science methodologies.

## License

MIT License
