"""
recommendations.py  —  clinical guidelines, precautions, and warning signs
for each of the 9 genetic disorder subclasses in the dataset.
"""

RECOMMENDATIONS: dict[str, dict] = {
    "Alzheimer's": {
        "description": (
            "A progressive neurological disorder that destroys memory and other mental functions. "
            "It is the most common cause of dementia, affecting millions worldwide."
        ),
        "precautions": [
            "Maintain cognitive stimulation: puzzles, reading, social activities.",
            "Follow a Mediterranean-style diet rich in omega-3 fatty acids.",
            "Engage in regular aerobic exercise (30 min, 5 days/week).",
            "Control cardiovascular risk factors: blood pressure, cholesterol, diabetes.",
            "Avoid smoking and excessive alcohol consumption.",
            "Ensure adequate, consistent sleep (7–9 hours per night).",
        ],
        "guidelines": [
            "Genetic counselling for first-degree relatives.",
            "Annual cognitive screening using validated tools (MMSE, MoCA).",
            "Review all medications — anticholinergics may worsen symptoms.",
            "Occupational therapy assessment for home-safety modifications.",
            "Consider referral to a specialist memory clinic for full evaluation.",
        ],
        "when_to_seek_help": [
            "Sudden or rapid worsening of memory or confusion.",
            "Personality changes, aggression, or delusions.",
            "Difficulty with daily activities (dressing, cooking, finances).",
            "Signs of depression or significant social withdrawal.",
        ],
        "genetic_note": "APOE-ε4 allele is the strongest genetic risk factor. Rare early-onset forms are caused by mutations in APP, PSEN1, or PSEN2.",
    },

    "Cancer": {
        "description": (
            "A broad group of diseases in which abnormal cells grow uncontrollably "
            "and may invade or spread to other parts of the body."
        ),
        "precautions": [
            "Keep all recommended screening appointments (mammography, colonoscopy, PSA).",
            "Maintain a healthy body weight — obesity raises the risk of many cancers.",
            "Limit alcohol: ≤ 1 drink/day (women), ≤ 2/day (men).",
            "Use sunscreen (SPF ≥ 30) and avoid UV tanning beds.",
            "Avoid all tobacco products.",
            "Eat a diet high in fruits, vegetables, and whole grains.",
        ],
        "guidelines": [
            "BRCA1/BRCA2 testing for those with family history of breast/ovarian cancer.",
            "Lynch syndrome screening for family history of colorectal/endometrial cancer.",
            "Follow staging-specific treatment plan from your oncologist.",
            "Palliative care consultation for symptom management at any stage.",
        ],
        "when_to_seek_help": [
            "Unexplained weight loss > 5 kg over 6 months.",
            "Persistent unexplained pain, fatigue, or fever.",
            "A new lump, swelling, or skin change.",
            "Abnormal bleeding or unusual discharge.",
            "Persistent cough, hoarseness, or difficulty swallowing.",
        ],
        "genetic_note": "Key hereditary cancer genes include BRCA1, BRCA2, TP53, APC, MLH1, and MSH2.",
    },

    "Cystic fibrosis": {
        "description": (
            "An inherited disorder causing thick, sticky mucus to build up in the lungs, "
            "digestive system, and other organs, leading to life-threatening complications."
        ),
        "precautions": [
            "Perform airway clearance therapy (chest physiotherapy) every day.",
            "Take all prescribed pancreatic enzyme replacement with every meal and snack.",
            "Stay well hydrated — extra fluids in hot weather or during exercise.",
            "Receive annual influenza and pneumococcal vaccinations.",
            "Avoid people with active respiratory infections.",
            "Do not smoke or be exposed to second-hand smoke.",
        ],
        "guidelines": [
            "Carrier testing recommended for partners of CF patients before conception.",
            "Quarterly review at a specialist CF centre.",
            "Regular pulmonary function tests (FEV1, FVC).",
            "CFTR modulator therapy (e.g., elexacaftor/tezacaftor/ivacaftor) if eligible.",
            "Annual oral glucose tolerance test to screen for CF-related diabetes.",
            "DEXA scan every 1–5 years to monitor bone density.",
        ],
        "when_to_seek_help": [
            "Increased cough, sputum production, or change in sputum colour.",
            "Significant drop in FEV1 (≥ 10% from personal best).",
            "Haemoptysis (coughing up blood).",
            "Unexplained weight loss or poor appetite.",
        ],
        "genetic_note": "Caused by mutations in the CFTR gene. F508del is present in ~85% of CF patients (autosomal recessive).",
    },

    "Diabetes": {
        "description": (
            "A chronic metabolic condition in which the body cannot properly regulate "
            "blood glucose, either due to insufficient insulin or insulin resistance."
        ),
        "precautions": [
            "Monitor blood glucose as advised — fasting, postprandial, and HbA1c.",
            "Follow a low-glycaemic-index diet; limit refined sugars and saturated fats.",
            "Exercise at least 150 minutes of moderate aerobic activity per week.",
            "Inspect feet daily for cuts, sores, blisters, or signs of infection.",
            "Take all diabetes medications consistently and on schedule.",
            "Maintain blood pressure < 130/80 mmHg.",
        ],
        "guidelines": [
            "HbA1c target ≤ 53 mmol/mol (7%) for most adults.",
            "Annual dilated funduscopy to screen for diabetic retinopathy.",
            "Annual urine albumin-to-creatinine ratio for nephropathy screening.",
            "Annual lipid panel and cardiovascular risk assessment.",
            "Dental check-ups every 6 months — periodontal disease worsens control.",
        ],
        "when_to_seek_help": [
            "Blood glucose persistently > 15 mmol/L or < 3.5 mmol/L.",
            "DKA symptoms: vomiting, abdominal pain, rapid breathing, fruity breath.",
            "Any foot wound not healing within 48 hours.",
            "Sudden change in vision.",
        ],
        "genetic_note": "MODY subtypes are caused by single-gene mutations (GCK, HNF1A, etc.). Type 1 diabetes has strong HLA associations.",
    },

    "Hemochromatosis": {
        "description": (
            "An inherited disorder in which the body absorbs too much dietary iron, "
            "causing it to accumulate in organs such as the liver, heart, and pancreas."
        ),
        "precautions": [
            "Avoid iron supplements and high-dose vitamin C (enhances iron absorption).",
            "Limit alcohol — it accelerates liver damage from iron overload.",
            "Avoid raw shellfish (higher risk of Vibrio vulnificus infection).",
            "Do not follow a high-red-meat diet.",
            "Screen all first-degree relatives with serum ferritin and transferrin saturation.",
        ],
        "guidelines": [
            "Therapeutic phlebotomy (venesection) until serum ferritin < 50 µg/L.",
            "Maintenance phlebotomy 2–4 times per year once target is reached.",
            "HFE gene testing (C282Y, H63D) for all family members.",
            "Liver biopsy or FibroScan if ferritin > 1000 µg/L or raised transaminases.",
            "Annual liver function tests and ferritin level monitoring.",
        ],
        "when_to_seek_help": [
            "Persistent fatigue, joint pain, or upper abdominal pain.",
            "Bronze skin discolouration or loss of body hair.",
            "Signs of liver disease: jaundice, abdominal swelling.",
            "Erectile dysfunction or irregular menstrual periods.",
        ],
        "genetic_note": "Autosomal recessive — C282Y homozygosity in the HFE gene is the most common cause.",
    },

    "Leber's hereditary optic neuropathy": {
        "description": (
            "A mitochondrially inherited disorder causing sudden, painless loss of central "
            "vision, predominantly affecting young adult males."
        ),
        "precautions": [
            "Avoid tobacco — smoking dramatically worsens visual outcomes.",
            "Avoid excessive alcohol consumption.",
            "Protect eyes from strong sunlight with UV-protective glasses.",
            "Avoid drugs that impair mitochondrial function (e.g., ethambutol, linezolid).",
            "Genetic counselling for all maternal relatives.",
        ],
        "guidelines": [
            "Ophthalmology review every 6 months; more frequently in acute phase.",
            "Idebenone (300 mg/day) — begin early to preserve remaining vision.",
            "Low-vision rehabilitation and assistive technology referral.",
            "Mitochondrial DNA testing for all maternal relatives.",
            "Neurological review — a minority of patients develop associated features.",
        ],
        "when_to_seek_help": [
            "Any sudden or progressive loss of central vision.",
            "Enlargement of a central blind spot (scotoma).",
            "Colour vision disturbance.",
            "Neurological symptoms: tremor, ataxia, or muscle weakness.",
        ],
        "genetic_note": "Caused by mtDNA point mutations: m.11778G>A (ND4, ~70%), m.3460G>A (ND1), m.14484T>C (ND6). Maternally inherited.",
    },

    "Leigh syndrome": {
        "description": (
            "A severe early-onset neurological disorder characterised by progressive "
            "loss of mental and movement abilities due to mitochondrial dysfunction."
        ),
        "precautions": [
            "Avoid metabolic stressors: infections, prolonged fasting, high carbohydrate loads.",
            "Ensure adequate hydration and nutrition at all times.",
            "Avoid valproate and other drugs that inhibit the mitochondrial respiratory chain.",
            "Establish an emergency illness protocol with your metabolic team.",
        ],
        "guidelines": [
            "Co-management by a neurologist and metabolic specialist.",
            "High-dose riboflavin (B2) if ACAD9 or ETFDH mutations are identified.",
            "Thiamine supplementation if PDHA1 mutations are present.",
            "Ketogenic diet may benefit selected genetic subtypes.",
            "Supportive therapy: physiotherapy, speech, and feeding support.",
            "Early palliative and ethics team involvement — involve the family.",
        ],
        "when_to_seek_help": [
            "Acute neurological deterioration — new seizures or loss of consciousness.",
            "Respiratory distress or apnoea.",
            "Vomiting, inability to feed, or high fever.",
            "Regression of any previously acquired developmental milestone.",
        ],
        "genetic_note": "Most commonly caused by mutations in SURF1, SCO2, COX10, or mitochondrial DNA. Inheritance can be autosomal recessive, X-linked, or mitochondrial.",
    },

    "Mitochondrial myopathy": {
        "description": (
            "A group of muscle diseases caused by mitochondrial dysfunction, "
            "leading to exercise intolerance, proximal weakness, and multi-system involvement."
        ),
        "precautions": [
            "Pace activities — avoid exhaustion and prolonged strenuous exertion.",
            "Stay well hydrated, especially during exercise.",
            "Avoid prolonged fasting.",
            "Avoid medications toxic to mitochondria: high-dose statins, valproate, aminoglycosides.",
            "Inform all treating clinicians of your diagnosis before any procedure.",
        ],
        "guidelines": [
            "Annual cardiology review — cardiomyopathy and conduction defects are common.",
            "Annual ophthalmology review — ptosis and external ophthalmoplegia screening.",
            "Endocrine assessment — diabetes and hypothyroidism are associated.",
            "Annual audiological assessment — sensorineural hearing loss is common.",
            "Individually tailored physiotherapy to avoid overexertion.",
            "Coenzyme Q10 supplementation — evidence limited but low risk; discuss with specialist.",
        ],
        "when_to_seek_help": [
            "Rapid increase in muscle weakness or exercise intolerance.",
            "Palpitations, syncope, or chest pain.",
            "Ptosis affecting vision or new diplopia.",
            "New or worsening hearing loss or tinnitus.",
        ],
        "genetic_note": "Commonly caused by large-scale mtDNA deletions or point mutations (e.g., m.3243A>G for MELAS, m.8344A>G for MERRF).",
    },

    "Tay-Sachs": {
        "description": (
            "A rare inherited disorder that progressively destroys nerve cells in the "
            "brain and spinal cord, most commonly presenting in infancy."
        ),
        "precautions": [
            "Carrier screening strongly recommended in Ashkenazi Jewish, French-Canadian, and Cajun communities.",
            "Genetic counselling before conception for all carriers.",
            "Protect against infections — respiratory infections can accelerate neurological decline.",
            "Apply safe feeding practices — aspiration risk increases with disease progression.",
        ],
        "guidelines": [
            "Neurologist and metabolic specialist co-management.",
            "Supportive palliative care is the current mainstay — no disease-modifying therapy is approved.",
            "Anti-epileptic therapy for seizure management.",
            "Physiotherapy and occupational therapy for comfort and preserved function.",
            "Nutritional support and gastrostomy feeding when oral feeding becomes unsafe.",
            "Psychological and bereavement support for the family throughout.",
        ],
        "when_to_seek_help": [
            "Exaggerated startle response or developmental regression in an infant.",
            "Seizures not controlled by current medication.",
            "Respiratory distress or recurrent chest infections.",
            "Any rapid change in neurological status.",
        ],
        "genetic_note": "Autosomal recessive — caused by mutations in HEXA (beta-hexosaminidase A alpha subunit). Carrier frequency ~1/27 in Ashkenazi Jews.",
    },
}


def get_recommendation(subclass_name: str) -> dict:
    return RECOMMENDATIONS.get(subclass_name, {
        "description": "No specific recommendation available for this subclass.",
        "precautions": [],
        "guidelines": [],
        "when_to_seek_help": [],
        "genetic_note": "Please consult a qualified clinical geneticist.",
    })
