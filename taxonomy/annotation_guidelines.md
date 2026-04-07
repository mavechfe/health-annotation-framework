# Clinical Text Annotation Guidelines

**Version:** 1.0  
**Effective Date:** April 2026  
**Project:** Health Data Annotation Framework  
**Prepared by:** Mariana Fernandes, Health Informatics Analyst

---

## 1. Purpose

This document provides standardized guidelines for annotating clinical text data. Annotators will classify clinical text snippets into predefined categories to generate high-quality labeled data for training healthcare NLP models. Consistency and adherence to these guidelines are critical for producing reliable training data.

## 2. Annotation Categories

Each clinical text snippet must be assigned exactly **one primary category** from the following taxonomy:

### 2.1 Diagnosis

**Definition:** Statements that identify or name a clinical condition, disease, disorder, or pathological finding.

**Include:**
- Named diseases and conditions (e.g., "Type 2 diabetes mellitus")
- Clinical assessments and impressions (e.g., "Consistent with community-acquired pneumonia")
- Staging or grading of disease (e.g., "Stage 3b CKD", "Kellgren-Lawrence grade 3")
- Differential diagnoses when the primary focus is identifying the condition
- Dental diagnoses (e.g., "Irreversible pulpitis", "Generalized moderate chronic periodontitis")

**Exclude:**
- Symptom descriptions without a named condition (see Symptom)
- Lab values without clinical interpretation (see Lab Result)

**Examples:**
- "Diagnosis: Type 2 diabetes mellitus, uncontrolled" --> **diagnosis**
- "Assessment: Bilateral knee osteoarthritis" --> **diagnosis**
- "Class II Division 1 malocclusion with 8mm overjet" --> **diagnosis**

### 2.2 Treatment

**Definition:** Descriptions of therapeutic interventions, care plans, management strategies, or follow-up plans. This includes non-pharmacological interventions.

**Include:**
- Care plans and management decisions (e.g., "Initiated insulin therapy")
- Lifestyle modification recommendations (e.g., "DASH diet, sodium restriction")
- Therapeutic goals and monitoring plans (e.g., "Target BP < 130/80 mmHg, follow-up in 4 weeks")
- Treatment timelines and protocols
- Dental treatment plans (e.g., "Fixed appliances upper and lower, estimated duration 18-24 months")

**Exclude:**
- Specific drug prescriptions with dosages (see Medication)
- Named surgical/clinical procedures (see Procedure)

**Examples:**
- "Lifestyle modifications discussed including DASH diet and regular exercise" --> **treatment**
- "Treatment plan: Fixed appliances, extraction of premolars considered" --> **treatment**
- "Recommend follow-up colonoscopy in 3 years pending pathology" --> **treatment**

### 2.3 Symptom

**Definition:** Patient-reported complaints or clinician-observed signs that describe the patient's current presentation, without assigning a specific diagnosis.

**Include:**
- Subjective complaints (e.g., "Sharp, intermittent chest pain radiating to left arm")
- Physical examination findings (e.g., "Bilateral cervical lymphadenopathy")
- Vital sign abnormalities when presented as clinical observations
- Dental symptoms (e.g., "Bilateral TMJ clicking and pain rated 6/10")
- Constitutional symptoms (e.g., "Fatigue, weight loss, night sweats")

**Exclude:**
- Named diagnoses derived from symptoms (see Diagnosis)
- Lab values that quantify findings (see Lab Result)

**Examples:**
- "Patient reports persistent fatigue and unintentional weight loss of 8kg" --> **symptom**
- "Burning sensation on tongue and palate for 6 weeks" --> **symptom**
- "Acute onset severe headache described as thunderclap, rated 10/10" --> **symptom**

### 2.4 Medication

**Definition:** References to pharmaceutical agents, including drug names, dosages, routes of administration, and frequency.

**Include:**
- Named drugs with dosage (e.g., "Metformin 500mg BID")
- Drug classes when specific to a prescription (e.g., "Statin therapy")
- Local anesthetics in dental procedures (e.g., "2% lidocaine with 1:100,000 epinephrine")
- Medication changes, titrations, or discontinuations
- Irrigation solutions in dental context (e.g., "2.5% NaOCl")

**Exclude:**
- General treatment strategies (see Treatment)
- Drug allergies listed in history (see Patient History)

**Examples:**
- "Started on Metformin 500mg BID with plan to titrate to 1000mg BID" --> **medication**
- "Levothyroxine 50mcg daily initiated" --> **medication**
- "Nebulized albuterol 2.5mg and ipratropium 0.5mg q4h" --> **medication**

### 2.5 Procedure

**Definition:** Specific clinical, surgical, or diagnostic procedures that were performed or are being performed, described with technical detail.

**Include:**
- Surgical procedures (e.g., "Snare polypectomy")
- Dental procedures (e.g., "Root canal therapy", "Extraction of impacted third molar")
- Diagnostic procedures (e.g., "Colonoscopy", "Incisional biopsy")
- Implant placement, crown cementation, and restorative procedures
- Imaging procedures when described as performed (e.g., "CT scan performed urgently")

**Exclude:**
- Imaging results and interpretations (see Lab Result or Diagnosis depending on content)
- Treatment plans that mention future procedures (see Treatment)

**Examples:**
- "Root canal therapy performed on tooth #19" --> **procedure**
- "Three sessile polyps removed by snare polypectomy" --> **procedure**
- "Composite resin restoration placed on tooth #8" --> **procedure**

### 2.6 Lab Result

**Definition:** Quantitative or qualitative laboratory values, diagnostic test results, or imaging findings presented as data.

**Include:**
- Blood test results with values (e.g., "HbA1c 9.1%", "WBC 12.4 x10^9/L")
- Urinalysis results
- Imaging findings and impressions (e.g., "No acute cardiopulmonary disease")
- Vital signs when presented as measurements (e.g., "SpO2 88% on room air")
- Arterial blood gas results
- Dental radiographic findings (e.g., "Horizontal bone loss generalized to 30%")

**Exclude:**
- Clinical interpretation of results that names a diagnosis (see Diagnosis)
- Ordering of tests (see Treatment)

**Examples:**
- "CBC results: WBC 12.4 x10^9/L, Hemoglobin 11.8 g/dL" --> **lab_result**
- "Chest X-ray: Lungs clear bilaterally, no acute cardiopulmonary disease" --> **lab_result**
- "ABG on admission: pH 7.32, pCO2 52, pO2 58" --> **lab_result**

### 2.7 Patient History

**Definition:** Background medical information about the patient including past medical history, surgical history, family history, social history, allergies, and demographic context.

**Include:**
- Past medical and surgical history (e.g., "Appendectomy 2005")
- Family history (e.g., "Father with MI at age 52")
- Social history (e.g., "Non-smoker, drinks alcohol socially")
- Allergy lists (e.g., "Penicillin - rash, Sulfa drugs - anaphylaxis")
- Current medication lists when presented as background information
- Demographic and preventive health context

**Exclude:**
- Current presenting symptoms (see Symptom)
- Current medication changes or new prescriptions (see Medication)

**Examples:**
- "Family history significant for coronary artery disease and type 2 diabetes" --> **patient_history**
- "Past medical history: Hypertension diagnosed 2018, Type 2 DM diagnosed 2020" --> **patient_history**
- "Patient is a 28-year-old female presenting for well-woman examination" --> **patient_history**

---

## 3. Edge Cases and Decision Rules

### 3.1 Mixed-Content Texts

When a clinical text contains elements from multiple categories, annotators should assign the category that represents the **primary clinical purpose** of the text:

- A discharge summary that lists medications but primarily describes a treatment plan --> **treatment**
- A lab report that includes a diagnostic interpretation --> **lab_result** (if the values are the primary content)
- A progress note describing symptoms leading to a named diagnosis --> **diagnosis** (if the diagnosis is stated)

### 3.2 Dental-Specific Guidance

- Periodontal probing depths and clinical attachment levels --> **lab_result** (they are measurements)
- Dental charting with caries detection --> **diagnosis**
- Operative dentistry notes describing a procedure step-by-step --> **procedure**
- Treatment planning for orthodontics --> **treatment**
- Radiographic findings (periapical radiolucency, bone loss) --> **lab_result**

### 3.3 Imaging Reports

- Imaging findings with measurements and observations --> **lab_result**
- Imaging interpretations that state a diagnosis --> **diagnosis**
- When both are present, prioritize based on which constitutes the majority of the text

### 3.4 Medication in Context

- New prescription with dosage as the primary content --> **medication**
- Medication listed as part of patient background/history --> **patient_history**
- Medication as part of a broader treatment plan discussion --> **treatment**

---

## 4. Annotation Procedure

1. **Read the full text** before assigning a category. Do not classify based on the first sentence alone.
2. **Identify the primary clinical purpose** of the text.
3. **Assign exactly one category** from the seven options above.
4. **Rate your confidence** on a scale of 1-5:
   - 5: Absolutely certain
   - 4: Very confident, minimal ambiguity
   - 3: Moderately confident, some ambiguity
   - 2: Uncertain between two categories
   - 1: Highly uncertain, text is ambiguous or unfamiliar
5. **If confidence is 1 or 2**, add a brief note explaining the ambiguity.

## 5. Quality Standards

- **Target inter-annotator agreement:** Cohen's Kappa >= 0.75 (substantial agreement)
- **Adjudication threshold:** Any text where annotators disagree will be reviewed by an adjudicator
- **Minimum annotation rate:** 15 texts per hour per annotator
- **Mandatory break:** 10-minute break after every 60 annotations to prevent fatigue-related errors

## 6. Common Pitfalls

- **Do not over-rely on keywords.** A text mentioning "Metformin" is not automatically "medication" if the primary content is a diagnosis of diabetes.
- **Consider the full context.** A discharge summary mentioning lab values in passing is still a treatment/diagnosis note if that is the primary purpose.
- **Dental terminology is clinical terminology.** Apply the same categorization rules to dental records as to general medical records.
- **Radiographic findings are lab results.** Imaging reports describing what was observed belong in lab_result, not procedure (even though an imaging procedure was performed).

---

## 7. Revision History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | April 2026 | Mariana Fernandes | Initial release |
