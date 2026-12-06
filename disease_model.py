"""
disease_model.py
----------------
Extracts computer-vision color, lesion, and texture features from leaf images
using OpenCV + NumPy + Pillow, loads the trained ML disease classifier
(`models/disease_model.pkl`), and returns diagnosis, confidence, severity,
and actionable treatment guidance.
"""

import os
import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DISEASE_MODEL_PATH = os.path.join(BASE_DIR, "models", "disease_model.pkl")

DISEASE_CLASSES = [
    "Healthy",
    "Leaf Blight",
    "Powdery Mildew",
    "Leaf Rust",
    "Leaf Spot",
    "Yellow Mosaic / Chlorosis",
]

FEATURE_NAMES = [
    "h_mean",
    "s_mean",
    "v_mean",
    "h_std",
    "s_std",
    "v_std",
    "exg_mean",
    "exg_std",
    "healthy_green_ratio",
    "yellow_chlorosis_ratio",
    "orange_rust_ratio",
    "brown_blight_ratio",
    "dark_necrosis_ratio",
    "white_powdery_ratio",
    "laplacian_var",
    "edge_density",
    "spot_count_norm",
    "large_blotch_ratio",
    "green_uniformity",
    "disease_affected_ratio",
]

DISEASE_KNOWLEDGE = {
    "Healthy": {
        "display_name": "Healthy Leaf",
        "severity_default": "None",
        "description": (
            "The leaf displays uniform chlorophyll coloration and intact tissue with "
            "no significant necrotic lesions, fungal coating, or chlorotic mottling."
        ),
        "causes": "Optimal nutrient balance, adequate hydration, and low pest/pathogen pressure.",
        "treatment": [
            "No chemical fungicide or bactericide spray is required.",
            "Continue balanced NPK fertilization and scheduled irrigation.",
            "Inspect undersides of leaves weekly for early pest or spore activity.",
        ],
        "prevention": "Maintain field sanitation, proper plant spacing, and periodic soil health monitoring.",
    },
    "Leaf Blight": {
        "display_name": "Leaf Blight (Early / Late Blight)",
        "severity_default": "High",
        "description": (
            "Fungal or bacterial blight characterized by expanding dark brown to black "
            "necrotic blotches, water-soaked margins, and premature leaf drying."
        ),
        "causes": "Prolonged leaf wetness, warm humid weather, overhead irrigation, or infected crop residue.",
        "treatment": [
            "Prune and destroy heavily blighted lower leaves away from the field.",
            "Apply copper oxychloride (0.25%) or mancozeb / azoxystrobin fungicide per label dosage.",
            "Switch from overhead watering to morning drip or furrow irrigation.",
        ],
        "prevention": "Use certified disease-free seeds, practice 2–3 year crop rotation, and improve canopy airflow.",
    },
    "Powdery Mildew": {
        "display_name": "Powdery Mildew",
        "severity_default": "Moderate",
        "description": (
            "Superficial white-to-grayish powdery fungal patches on upper and lower leaf "
            "surfaces that reduce photosynthesis and cause curling."
        ),
        "causes": "Dry-to-moderate daytime warmth combined with high nighttime humidity and dense shade.",
        "treatment": [
            "Spray wettable sulfur (2 g/L), potassium bicarbonate, or neem oil (3–5 mL/L) thoroughly.",
            "For severe outbreaks, apply systemic triazole or strobilurin fungicides as advised by an agronomist.",
            "Remove severely coated shoots to reduce airborne conidia spread.",
        ],
        "prevention": "Avoid excessive nitrogen fertilizer, prune dense canopies, and grow mildew-tolerant varieties.",
    },
    "Leaf Rust": {
        "display_name": "Leaf Rust",
        "severity_default": "Moderate",
        "description": (
            "Fungal infection producing raised reddish-orange to cinnamon-brown pustules "
            "that rupture the leaf epidermis and sap plant vigor."
        ),
        "causes": "Wind-borne rust urediniospores favored by morning dew, moderate temperatures, and humid air.",
        "treatment": [
            "Apply a protective/systemic fungicide such as propiconazole, tebuconazole, or sulfur dust.",
            "Remove heavily rusted leaves early before spores disperse across neighboring rows.",
            "Support plant recovery with balanced potassium nutrition.",
        ],
        "prevention": "Eliminate volunteer host weeds, sow rust-resistant cultivars, and avoid dense planting.",
    },
    "Leaf Spot": {
        "display_name": "Leaf Spot (Bacterial / Cercospora)",
        "severity_default": "Moderate",
        "description": (
            "Discrete circular or angular dark brown/black lesions often ringed by yellow "
            "chlorotic halos that merge under severe infection."
        ),
        "causes": "Rain splash dispersal of fungal spores or bacteria from soil debris onto lower foliage.",
        "treatment": [
            "Remove spotted lower foliage and avoid working in fields while leaves are wet.",
            "Apply copper-based bactericide/fungicide or chlorothalonil / neem formulation at 7–10 day intervals.",
            "Apply organic mulch around plant bases to block soil splash.",
        ],
        "prevention": "Sanitize tools, clear post-harvest crop debris, and maintain balanced potassium levels.",
    },
    "Yellow Mosaic / Chlorosis": {
        "display_name": "Yellow Mosaic / Nutrient Chlorosis",
        "severity_default": "Moderate",
        "description": (
            "Widespread interveinal yellowing or mottled green-yellow patterns indicating "
            "viral mosaic infection (often whitefly-transmitted) or nitrogen/iron/magnesium deficiency."
        ),
        "causes": "Sap-sucking insect vectors (whiteflies/aphids), root stress, or macronutrient/micronutrient deficiency.",
        "treatment": [
            "Inspect leaf undersides for whiteflies/aphids and install yellow sticky traps + neem oil spray.",
            "Rogue out severely stunted mosaic-infected plants if viral spread is suspected.",
            "Apply foliar NPK (19:19:19) or chelated iron/magnesium/zinc micronutrient spray if nutrient-related.",
        ],
        "prevention": "Control sucking pests early, test soil pH (target 6.0–7.0), and plant virus-tolerant hybrids.",
    },
}

_DISEASE_ARTIFACT = None

# Crop-group and crop-specific pesticide recommendations indexed by
# crop profile -> disease class -> list of recommended pesticides + bio-option.
_PULSE_CROPS = {
    "Chickpea",
    "Kidney Beans",
    "Pigeon Peas",
    "Moth Beans",
    "Mung Bean",
    "Black Gram",
    "Lentil",
}
_CUCURBIT_CROPS = {"Watermelon", "Muskmelon"}

_DISEASE_PESTICIDE_PROFILES = {
    "Rice": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP + Streptocycline", "type": "Bactericide + Fungicide", "dosage": "2.5 g/L + 0.1 g/L water", "interval": "Every 10 days (2 sprays)", "target": "Bacterial Leaf Blight & Brown Spot"},
                {"name": "Tricyclazole 75% WP (or Azoxystrobin 23% SC)", "type": "Systemic Fungicide", "dosage": "0.6 g/L (or 1 mL/L) water", "interval": "At booting & 12 days later", "target": "Rice Blast & Sheath Blight"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) foliar spray + Neem Cake soil incorporation",
            "safety": "Drain excess standing water before spraying; observe 15-day pre-harvest interval.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10–14 days", "target": "Surface fungal mycelium"},
                {"name": "Hexaconazole 5% EC", "type": "Systemic Fungicide", "dosage": "2.0 mL/L water", "interval": "Repeat once after 14 days", "target": "Foliar mildew & sheath infection"},
            ],
            "organic": "Neem Oil (Azadirachtin 1500 ppm) at 3 mL/L water",
            "safety": "Avoid mixing sulfur with oil sprays within 14 days.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Propiconazole 25% EC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Pustule & false smut suppression"},
                {"name": "Tebuconazole 25.9% EC", "type": "Triazole Fungicide", "dosage": "1.5 mL/L water", "interval": "1–2 sprays at early onset", "target": "Rust & grain discoloration"},
            ],
            "organic": "Bacillus subtilis bio-fungicide (5 g/L) spray",
            "safety": "Do not spray during peak flowering midday heat.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Brown Spot (Bipolaris oryzae)"},
                {"name": "Carbendazim 12% + Mancozeb 63% WP", "type": "Broad-Spectrum Fungicide", "dosage": "2.0 g/L water", "interval": "Every 12–14 days", "target": "Narrow brown leaf spot"},
            ],
            "organic": "Trichoderma viride (5 g/L) + Potash foliar booster",
            "safety": "Correct potassium/zinc deficiency alongside fungicide spray.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL", "type": "Systemic Insecticide (Vector Control)", "dosage": "0.5 mL/L water", "interval": "Once at early vector sighting", "target": "Leafhoppers / Planthoppers spreading Tungro virus"},
                {"name": "Thiamethoxam 25% WG", "type": "Neonicotinoid Insecticide", "dosage": "0.25 g/L water", "interval": "Repeat after 14 days if hoppers persist", "target": "Sap-sucking vectors"},
            ],
            "organic": "Neem Oil 1500 ppm (3 mL/L) + Chelated Zinc/Iron foliar spray",
            "safety": "If yellowing is uniform without hoppers, apply Urea + Zinc Sulfate instead of insecticide.",
        },
    },
    "Maize": {
        "Leaf Blight": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Turcicum & Maydis Leaf Blight"},
                {"name": "Azoxystrobin 18.2% + Difenoconazole 11.4% SC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "At knee-high / tasseling (14 days)", "target": "Northern Corn Leaf Blight"},
            ],
            "organic": "Trichoderma harzianum foliar spray (5 g/L)",
            "safety": "Ensure spray reaches lower whorl leaves; 14-day pre-harvest wait.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10–14 days", "target": "Foliar mildew patches"},
            ],
            "organic": "Potassium bicarbonate (5 g/L) + Neem Oil (3 mL/L)",
            "safety": "Spray early morning before leaf temperature exceeds 32°C.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Propiconazole 25% EC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Common & Southern Maize Rust"},
                {"name": "Pyraclostrobin 20% WG", "type": "Strobilurin Fungicide", "dosage": "1.0 g/L water", "interval": "Single protective spray at VT stage", "target": "Pustule spread"},
            ],
            "organic": "Sulfur 80% WP (2 g/L) preventive spray",
            "safety": "Wear protective mask and eye shield during whorl spraying.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Chlorothalonil 75% WP", "type": "Protectant Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10–12 days", "target": "Gray Leaf Spot"},
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Curvularia & Phaeosphaeria spot"},
            ],
            "organic": "Copper Oxychloride 50% WP (2 g/L)",
            "safety": "Rotate fungicide classes to prevent resistance.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Thiamethoxam 25% WG", "type": "Vector Insecticide", "dosage": "0.3 g/L water", "interval": "Every 14 days if aphids/leafhoppers seen", "target": "Maize Dwarf Mosaic & Streak vectors"},
                {"name": "Dimethoate 30% EC", "type": "Systemic Insecticide", "dosage": "1.5 mL/L water", "interval": "Single targeted spray", "target": "Corn leaf aphids"},
            ],
            "organic": "Neem Oil (3 mL/L) + NPK 19:19:19 foliar nutrition (5 g/L)",
            "safety": "Avoid spraying when honeybees visit tassels for pollen.",
        },
    },
    "Cotton": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP + Streptocycline", "type": "Bactericide + Fungicide", "dosage": "2.5 g/L + 0.1 g/L water", "interval": "Every 10–12 days", "target": "Bacterial Angular Leaf Spot / Black Arm"},
                {"name": "Captan 50% WP (or Mancozeb 75% WP)", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Alternaria Leaf Blight"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) spray",
            "safety": "Avoid overhead irrigation; 15-day pre-picking interval.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 12 days", "target": "Areolate / Powdery Mildew"},
                {"name": "Carbendazim 50% WP", "type": "Systemic Fungicide", "dosage": "1.0 g/L water", "interval": "Every 14 days", "target": "Grey Mildew (Ramularia)"},
            ],
            "organic": "Neem Oil 1500 ppm (4 mL/L) + Wettable Sulfur (2 g/L)",
            "safety": "Do not apply sulfur above 35°C to prevent leaf scorch.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–14 days", "target": "Cotton Leaf Rust"},
                {"name": "Propiconazole 25% EC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Severe rust pustules"},
            ],
            "organic": "Copper Hydroxide 77% WP (2 g/L)",
            "safety": "Ensure underside leaf coverage.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Propineb 70% WP (or Mancozeb 75% WP)", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Myrothecium & Cercospora Leaf Spot"},
                {"name": "Fluxapyroxad + Pyraclostrobin SC", "type": "Systemic Fungicide", "dosage": "0.6 mL/L water", "interval": "Every 14 days", "target": "Alternaria & Target Spot"},
            ],
            "organic": "Trichoderma viride (5 g/L) spray",
            "safety": "Clear fallen infected leaves between rows.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Flonicamid 50% WG (or Diafenthiuron 50% WP)", "type": "Whitefly / Jassid Insecticide", "dosage": "0.3 g/L (or 1.0 g/L) water", "interval": "Every 14 days (rotate actives)", "target": "Cotton Leaf Curl Virus whitefly vectors"},
                {"name": "Imidacloprid 17.8% SL", "type": "Systemic Insecticide", "dosage": "0.4 mL/L water", "interval": "Early vegetative stage", "target": "Aphids, jassids, whiteflies"},
            ],
            "organic": "Yellow sticky traps (12/acre) + Neem Oil 3000 ppm (3 mL/L) + Magnesium Sulfate (5 g/L)",
            "safety": "Avoid repeated synthetic pyrethroids which trigger whitefly resurgence.",
        },
    },
    "Grapes": {
        "Leaf Blight": {
            "items": [
                {"name": "Metalaxyl 8% + Mancozeb 64% WP", "type": "Systemic + Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days during humid spells", "target": "Downy Mildew & Blight lesions"},
                {"name": "Fosetyl-Al 80% WP", "type": "Systemic Fungicide", "dosage": "2.0 g/L water", "interval": "Every 12–14 days", "target": "Vine foliar blight"},
            ],
            "organic": "Bordeaux mixture (1%) or Copper Hydroxide (2 g/L)",
            "safety": "Observe 21-day pre-harvest interval for export/table grapes.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Myclobutanil 10% WP (or Penconazole 10% EC)", "type": "Systemic Triazole Fungicide", "dosage": "0.4 g/L (or 0.5 mL/L) water", "interval": "Every 10–14 days", "target": "Grape Powdery Mildew (Uncinula necator)"},
                {"name": "Wettable Sulfur 80% WP", "type": "Protectant Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10 days (pre-veraison)", "target": "Foliar & bunch mildew"},
            ],
            "organic": "Ampelomyces quisqualis bio-fungicide (5 g/L) or Potassium Bicarbonate (5 g/L)",
            "safety": "Stop sulfur sprays 3 weeks before harvest to avoid residue.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Tebuconazole 25.9% EC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Grapevine Leaf Rust"},
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Rust uredinia"},
            ],
            "organic": "Wettable Sulfur 80% WP (2 g/L)",
            "safety": "Maintain open trellis canopy for rapid dew drying.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Carbendazim 50% WP", "type": "Systemic Fungicide", "dosage": "1.0 g/L water", "interval": "Every 12 days", "target": "Anthracnose / Bird's Eye Spot"},
                {"name": "Copper Oxychloride 50% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Post-pruning & every 10 days", "target": "Bacterial & fungal spots"},
            ],
            "organic": "Neem Oil (3 mL/L) + Copper Soap spray",
            "safety": "Avoid spraying during active berry bloom.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL", "type": "Systemic Insecticide", "dosage": "0.3 mL/L water", "interval": "Every 14 days if mealybugs/hoppers present", "target": "Sap-sucking virus vectors"},
            ],
            "organic": "Chelated Iron (Fe-EDTA 1 g/L) + Magnesium Sulfate (4 g/L) foliar feed",
            "safety": "Check soil pH and root-zone drainage; calcareous soils often trigger iron chlorosis.",
        },
    },
    "Mango": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP", "type": "Bactericide + Fungicide", "dosage": "3.0 g/L water", "interval": "Every 12–15 days", "target": "Bacterial Canker & Blossom/Leaf Blight"},
                {"name": "Carbendazim 12% + Mancozeb 63% WP", "type": "Systemic + Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 14 days", "target": "Anthracnose & Dieback"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) + Pruning dead twigs",
            "safety": "Apply copper paste to pruned cut ends.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "At panicle emergence & 15 days later", "target": "Mango Powdery Mildew (Oidium mangiferae)"},
                {"name": "Hexaconazole 5% EC (or Triadimefon 25% WP)", "type": "Systemic Fungicide", "dosage": "1.0 mL/L (or 1.0 g/L) water", "interval": "Every 14 days", "target": "Severe panicle/leaf mildew"},
            ],
            "organic": "Neem Oil 1500 ppm (3–5 mL/L) spray in evening",
            "safety": "Protect pollinators by spraying late afternoon during flowering.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Bordeaux Mixture 1% (or Copper Hydroxide 77% WP)", "type": "Protectant Algaecide/Fungicide", "dosage": "2.0 g/L water", "interval": "Every 15 days during monsoon", "target": "Red Rust (Cephaleuros) & fungal rust"},
            ],
            "organic": "Potassium silicate + Neem Oil (4 mL/L)",
            "safety": "Prune dense inner canopy branches to reduce humidity.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 14 days", "target": "Anthracnose & Grey Leaf Spot"},
                {"name": "Thiophanate-Methyl 70% WP", "type": "Systemic Fungicide", "dosage": "1.0 g/L water", "interval": "Every 14 days", "target": "Pestalotiopsis leaf spot"},
            ],
            "organic": "Copper Oxychloride 50% WP (2.5 g/L)",
            "safety": "Observe 14-day pre-harvest interval.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL (or Lambda-Cyhalothrin 5% EC)", "type": "Systemic Insecticide", "dosage": "0.4 mL/L water", "interval": "At new flush emergence", "target": "Mango Hoppers, Scale & Thrips"},
            ],
            "organic": "Neem Oil (3 mL/L) + Zinc Sulfate (2 g/L) & Borax (1 g/L) micronutrient spray",
            "safety": "Never spray broad-spectrum insecticides during peak bee pollination.",
        },
    },
    "Banana": {
        "Leaf Blight": {
            "items": [
                {"name": "Propiconazole 25% EC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water + 1 mL/L sticker", "interval": "Every 15 days", "target": "Black & Yellow Sigatoka Leaf Blight"},
                {"name": "Mancozeb 75% WP (or Chlorothalonil 75% WP)", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Alternate with systemic spray", "target": "Sigatoka streaks"},
            ],
            "organic": "Mineral horticultural oil (5 mL/L) + Bacillus subtilis",
            "safety": "De-leaf and burn severely blighted older leaves before spraying.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 14 days", "target": "Surface fungal growth"},
            ],
            "organic": "Neem Oil (3 mL/L) + soap surfactant",
            "safety": "Avoid spraying directly onto young developing fruit fingers under hot sun.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Azoxystrobin 23% SC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 15 days", "target": "Cordana & Rust foliar lesions"},
            ],
            "organic": "Copper Oxychloride 50% WP (2.5 g/L)",
            "safety": "Improve mat drainage to reduce stress.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Carbendazim 50% WP", "type": "Systemic Fungicide", "dosage": "1.0 g/L water", "interval": "Every 15 days", "target": "Sigatoka & Freckle Leaf Spot"},
                {"name": "Copper Oxychloride 50% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 14 days", "target": "Banana Freckle"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) foliar spray",
            "safety": "Always add non-ionic wetting agent for waxy banana leaves.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Dimethoate 30% EC (or Imidacloprid 17.8% SL)", "type": "Vector Insecticide", "dosage": "1.5 mL/L (or 0.4 mL/L) water", "interval": "Single vector spray", "target": "Banana Aphid (Bunchy Top / Cucumber Mosaic vector)"},
            ],
            "organic": "Uproot virus-infected suckers + Neem Oil (3 mL/L) + Potash/Magnesium spray",
            "safety": "Use virus-indexed tissue culture suckers for replanting.",
        },
    },
    "Apple": {
        "Leaf Blight": {
            "items": [
                {"name": "Captan 50% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–14 days", "target": "Marssonina Blotch & Leaf Blight"},
                {"name": "Difenoconazole 25% EC", "type": "Systemic Fungicide", "dosage": "0.5 mL/L water", "interval": "Every 14 days", "target": "Apple Scab & Premature Leaf Fall"},
            ],
            "organic": "Copper Hydroxide (2 g/L) at dormant/green tip + Neem Oil",
            "safety": "Observe 21-day pre-harvest interval; rake fallen leaves in autumn.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Myclobutanil 10% WP (or Hexaconazole 5% EC)", "type": "Systemic Fungicide", "dosage": "0.4 g/L (or 0.5 mL/L) water", "interval": "Every 12–14 days from pink bud", "target": "Apple Powdery Mildew (Podosphaera leucotricha)"},
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10 days", "target": "Shoot & leaf mildew"},
            ],
            "organic": "Potassium Bicarbonate (5 g/L) + Horticultural Oil",
            "safety": "Prune silvered terminal shoots during winter.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–14 days from petal fall", "target": "Cedar Apple Rust"},
                {"name": "Myclobutanil 10% WP", "type": "Systemic Fungicide", "dosage": "0.4 g/L water", "interval": "Every 14 days", "target": "Rust & Scab dual control"},
            ],
            "organic": "Liquid Lime Sulfur or Wettable Sulfur (2 g/L)",
            "safety": "Do not spray insecticides during full bloom.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Dodine 65% WP (or Captan 50% WP)", "type": "Protectant Fungicide", "dosage": "1.0 g/L (or 2.5 g/L) water", "interval": "Every 10–14 days", "target": "Frogeye Leaf Spot & Alternaria Blotch"},
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 12 days", "target": "Foliar spotting"},
            ],
            "organic": "Bacillus amyloliquefaciens bio-fungicide",
            "safety": "Prune out dead fire-blight/black-rot wood.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Thiamethoxam 25% WG", "type": "Systemic Insecticide", "dosage": "0.25 g/L water", "interval": "Post-petal fall if aphids/mites active", "target": "Woolly Apple Aphid & Leafhoppers"},
            ],
            "organic": "Neem Oil (3 mL/L) + Chelated Iron / Zinc / Boron foliar feed",
            "safety": "Maintain orchard soil pH 6.0–6.8 for micronutrient uptake.",
        },
    },
    "Orange": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP + Streptocycline", "type": "Bactericide + Fungicide", "dosage": "2.5 g/L + 0.1 g/L water", "interval": "Every 15 days during new flush", "target": "Citrus Canker & Twig Blight"},
                {"name": "Fosetyl-Al 80% WP", "type": "Systemic Fungicide", "dosage": "2.5 g/L water", "interval": "Every 21 days", "target": "Phytophthora Blight & Gummosis"},
            ],
            "organic": "Bordeaux Mixture 1% + Neem Oil (3 mL/L) for leaf miner control",
            "safety": "Control citrus leaf miner first because tunnels invite canker bacteria.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 12–14 days", "target": "Citrus Powdery Mildew"},
                {"name": "Carbendazim 50% WP", "type": "Systemic Fungicide", "dosage": "1.0 g/L water", "interval": "Every 15 days", "target": "Tender flush mildew"},
            ],
            "organic": "Neem Oil 1500 ppm (3 mL/L)",
            "safety": "Avoid sulfur application during hot dry winds (>34°C).",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 14 days", "target": "Rust & Scab lesions"},
            ],
            "organic": "Wettable Sulfur 80% WP (2 g/L) (also suppresses citrus rust mites)",
            "safety": "Check leaf underside with hand lens for rust mites.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Copper Hydroxide 77% WP", "type": "Bactericide / Fungicide", "dosage": "2.0 g/L water", "interval": "Every 15 days", "target": "Greasy Spot & Alternaria Leaf Spot"},
                {"name": "Azoxystrobin 23% SC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14–21 days", "target": "Citrus Melanose & Spot"},
            ],
            "organic": "Horticultural spray oil (5 mL/L)",
            "safety": "Observe 14-day pre-harvest interval.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL (or Thiamethoxam 25% WG)", "type": "Systemic Insecticide", "dosage": "0.5 mL/L (or 0.3 g/L) water", "interval": "At every new vegetative flush", "target": "Asian Citrus Psyllid (HLB/Greening vector) & Aphids"},
            ],
            "organic": "Neem Oil (3 mL/L) + Foliar Zinc Sulfate (3 g/L) & Magnesium Sulfate (4 g/L)",
            "safety": "Protect bees; spray at dusk after pollinator activity stops.",
        },
    },
    "Coffee": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP", "type": "Protectant Fungicide", "dosage": "3.0 g/L water", "interval": "Pre-monsoon & mid-monsoon", "target": "Black Rot & Koleroga Leaf Blight"},
            ],
            "organic": "1% Bordeaux Mixture + Shade regulation",
            "safety": "Ensure thorough coverage on berry clusters and underside foliage.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 14 days", "target": "Surface fungal growth"},
            ],
            "organic": "Neem Oil (3 mL/L) spray",
            "safety": "Avoid spraying in bright midday heat.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Copper Oxychloride 50% WP (or 0.5% Bordeaux Mixture)", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Pre-monsoon, mid-monsoon & post-monsoon", "target": "Coffee Leaf Rust (Hemileia vastatrix)"},
                {"name": "Hexaconazole 5% EC (or Propiconazole 25% EC)", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "1–2 curative sprays at rust flare-up", "target": "Underside rust pustules"},
            ],
            "organic": "Bacillus subtilis bio-fungicide + balanced potash & shade management",
            "safety": "Direct nozzles upward toward leaf undersides where rust spores germinate.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Mancozeb 75% WP (or Captan 50% WP)", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 14 days", "target": "Cercospora Brown Eye Spot"},
            ],
            "organic": "Copper Hydroxide (2 g/L) + organic mulch",
            "safety": "Maintain balanced nitrogen and shade to reduce Brown Eye Spot.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Quinalphos 25% EC (or Imidacloprid 17.8% SL)", "type": "Insecticide", "dosage": "1.5 mL/L (or 0.4 mL/L) water", "interval": "Spot-spray infested bushes", "target": "Coffee Green Scale & Mealybugs"},
            ],
            "organic": "Verticillium lecanii (5 g/L) + Neem Oil (3 mL/L) + Lime/Magnesium soil correction",
            "safety": "Target ant colonies attending scale insects.",
        },
    },
    "Pomegranate": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP + Streptocycline", "type": "Bactericide + Fungicide", "dosage": "2.5 g/L + 0.1 g/L water", "interval": "Every 10–12 days", "target": "Bacterial Blight (Telya / Xanthomonas)"},
                {"name": "Bromopol (Bacterinashak) + Copper Hydroxide", "type": "Bactericide", "dosage": "0.5 g/L + 2.0 g/L water", "interval": "Rotate every 12 days", "target": "Stem & leaf blight"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) + Neem Oil (3 mL/L)",
            "safety": "Disinfect secateurs with sodium hypochlorite between trees.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP (or Penconazole 10% EC)", "type": "Fungicide", "dosage": "2.0 g/L (or 0.5 mL/L) water", "interval": "Every 12–14 days", "target": "Foliar & flower mildew"},
            ],
            "organic": "Potassium Bicarbonate (5 g/L)",
            "safety": "Avoid spraying harsh chemicals during peak flower set.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 12 days", "target": "Foliar rust & blight"},
            ],
            "organic": "Copper Oxychloride (2 g/L)",
            "safety": "Observe 15-day pre-harvest interval.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Carbendazim 12% + Mancozeb 63% WP", "type": "Broad-Spectrum Fungicide", "dosage": "2.0 g/L water", "interval": "Every 12–14 days", "target": "Cercospora & Alternaria Leaf/Fruit Spot"},
                {"name": "Azoxystrobin 23% SC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Anthracnose & Spot"},
            ],
            "organic": "Trichoderma viride (5 g/L) + Neem Oil",
            "safety": "Avoid overhead irrigation onto developing fruits.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL (or Acetamiprid 20% SP)", "type": "Systemic Insecticide", "dosage": "0.4 mL/L (or 0.3 g/L) water", "interval": "Every 14 days if thrips/whiteflies seen", "target": "Aphids, Thrips & Whiteflies"},
            ],
            "organic": "Neem Oil (3 mL/L) + Micronutrient mix (Zn + Fe + B at 2 g/L)",
            "safety": "Spray late evening to safeguard orchard pollinators.",
        },
    },
    "Papaya": {
        "Leaf Blight": {
            "items": [
                {"name": "Mancozeb 75% WP (or Metalaxyl + Mancozeb)", "type": "Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–14 days", "target": "Phytophthora Blight & Stem Rot"},
            ],
            "organic": "Trichoderma viride drench + Copper Oxychloride (2.5 g/L)",
            "safety": "Ensure raised-bed drainage around collars.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP (or Dinocap / Myclobutanil)", "type": "Fungicide", "dosage": "2.0 g/L (or 0.4 g/L) water", "interval": "Every 12–14 days", "target": "Papaya Powdery Mildew (Oidium caricae)"},
            ],
            "organic": "Neem Oil (3 mL/L) + Potassium Bicarbonate (4 g/L)",
            "safety": "Do not spray sulfur when air temperature exceeds 33°C.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.0 g/L water", "interval": "Every 14 days", "target": "Foliar rust & fungal spots"},
            ],
            "organic": "Copper Hydroxide (2 g/L)",
            "safety": "Observe 7–10 day interval before harvesting ripe fruit.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Chlorothalonil 75% WP (or Mancozeb 75% WP)", "type": "Protectant Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10–14 days", "target": "Black Spot (Asperisporium) & Corynespora Spot"},
            ],
            "organic": "Copper Oxychloride 50% WP (2.5 g/L)",
            "safety": "Remove severely spotted bottom leaves.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL (or Dimethoate 30% EC)", "type": "Vector Insecticide", "dosage": "0.4 mL/L (or 1.5 mL/L) water", "interval": "Every 14 days for aphid control", "target": "Aphids transmitting Papaya Ringspot Virus (PRSV)"},
            ],
            "organic": "Rogue infected plants + Neem Oil (3 mL/L) + Border barrier crop (maize)",
            "safety": "Chemical sprays cannot cure PRSV directly—vector control & roguing are essential.",
        },
    },
    "Coconut": {
        "Leaf Blight": {
            "items": [
                {"name": "Copper Oxychloride 50% WP (or 1% Bordeaux Mixture)", "type": "Protectant Fungicide", "dosage": "3.0 g/L water", "interval": "Pre- & post-monsoon crown spray", "target": "Bud Rot & Grey Leaf Blight"},
                {"name": "Hexaconazole 5% EC", "type": "Systemic Fungicide", "dosage": "2.0 mL/L water (crown/root feeding per advisory)", "interval": "Every 21 days if needed", "target": "Severe blight"},
            ],
            "organic": "Trichoderma viride cake/paste in leaf axils + Neem Cake",
            "safety": "Clean dried spathes and crown debris before spraying.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 15 days (nursery/young palms)", "target": "Surface fungal coating"},
            ],
            "organic": "Neem Oil (4 mL/L) spray",
            "safety": "Mainly needed for seedlings and young palms.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 15 days", "target": "Foliar rust & leaf rot"},
            ],
            "organic": "Copper Hydroxide (2 g/L)",
            "safety": "Ensure potash & boron soil nutrition.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Carbendazim 12% + Mancozeb 63% WP", "type": "Fungicide", "dosage": "2.0 g/L water", "interval": "Every 15 days", "target": "Grey Leaf Spot (Pestalotiopsis palmarum) & Leaf Rot"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) + Potash fertilizer",
            "safety": "Burn heavily spotted pruned fronds away from nursery.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL (or Azadirachtin 10000 ppm)", "type": "Systemic / Botanical Insecticide", "dosage": "0.5 mL/L (or 2 mL/L) water", "interval": "Every 21 days if whitefly severe", "target": "Rugose Spiraling Whitefly & Lace Bug"},
            ],
            "organic": "Encarsia parasitic wasps + Isaria fumosorosea (5 g/L) + Boron/Magnesium application",
            "safety": "Avoid broad-spectrum sprays in coconut crowns to preserve natural whitefly predators.",
        },
    },
    "Jute": {
        "Leaf Blight": {
            "items": [
                {"name": "Carbendazim 50% WP (or Mancozeb 75% WP)", "type": "Fungicide", "dosage": "1.5 g/L (or 2.5 g/L) water", "interval": "Every 12–14 days", "target": "Stem Rot & Leaf Blight (Macrophomina)"},
            ],
            "organic": "Trichoderma viride seed/foliar treatment",
            "safety": "Ensure proper field drainage during monsoon.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 12 days", "target": "Foliar powdery mildew"},
            ],
            "organic": "Neem Oil (3 mL/L)",
            "safety": "Spray early morning.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Propiconazole 25% EC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Foliar rust lesions"},
            ],
            "organic": "Wettable Sulfur (2 g/L)",
            "safety": "Wear protective gear during tall-stand spraying.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Copper Oxychloride 50% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 12 days", "target": "Anthracnose & Cercospora Leaf Spot"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L)",
            "safety": "Avoid water stagnation.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL", "type": "Vector Insecticide", "dosage": "0.4 mL/L water", "interval": "Once at early vector build-up", "target": "Whitefly transmitting Jute Leaf Mosaic"},
            ],
            "organic": "Neem Oil (3 mL/L) + Yellow sticky traps",
            "safety": "Rogue mosaic-affected young seedlings early.",
        },
    },
    "Pulses": {
        "Leaf Blight": {
            "items": [
                {"name": "Mancozeb 75% WP (or Chlorothalonil 75% WP)", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–12 days", "target": "Ascochyta Blight & Alternaria Blight"},
                {"name": "Azoxystrobin 23% SC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Pod & Leaf Blight"},
            ],
            "organic": "Trichoderma viride (5 g/L) + Copper Oxychloride (2 g/L)",
            "safety": "Observe 14-day pre-harvest interval for green pods.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–14 days", "target": "Pulse Powdery Mildew (Erysiphe polygoni)"},
                {"name": "Hexaconazole 5% EC (or Carbendazim 50% WP)", "type": "Systemic Fungicide", "dosage": "1.0 mL/L (or 1.0 g/L) water", "interval": "Every 14 days", "target": "Severe pod & leaf mildew"},
            ],
            "organic": "Neem Oil 1500 ppm (3 mL/L)",
            "safety": "Spray at first white speck appearance to protect pod filling.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Propiconazole 25% EC (or Tebuconazole 25.9% EC)", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Pulse Rust (Uromyces)"},
                {"name": "Mancozeb 75% WP", "type": "Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Early rust pustules"},
            ],
            "organic": "Wettable Sulfur 80% WP (2 g/L)",
            "safety": "Use rust-tolerant varieties in next season.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Carbendazim 12% + Mancozeb 63% WP", "type": "Broad-Spectrum Fungicide", "dosage": "2.0 g/L water", "interval": "Every 12 days", "target": "Cercospora & Myrothecium Leaf Spot"},
            ],
            "organic": "Copper Oxychloride 50% WP (2 g/L)",
            "safety": "Avoid field entry while dew is heavy.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Thiamethoxam 25% WG (or Imidacloprid 17.8% SL)", "type": "Vector Insecticide", "dosage": "0.3 g/L (or 0.4 mL/L) water", "interval": "Every 12–14 days at vegetative stage", "target": "Whitefly (Bemisia tabaci) spreading Yellow Mosaic Virus (YMV)"},
            ],
            "organic": "Yellow sticky traps + Neem Oil 1500 ppm (3 mL/L) + Rogue early YMV plants",
            "safety": "Spray during morning/evening when bees are inactive.",
        },
    },
    "Cucurbits": {
        "Leaf Blight": {
            "items": [
                {"name": "Metalaxyl 8% + Mancozeb 64% WP", "type": "Systemic + Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 7–10 days", "target": "Downy Mildew & Alternaria Leaf Blight"},
                {"name": "Cymoxanil 8% + Mancozeb 64% WP", "type": "Curative Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10 days", "target": "Gummy Stem Blight"},
            ],
            "organic": "Copper Hydroxide (2 g/L) + Drip irrigation",
            "safety": "Observe 7–10 day harvest interval for melons.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Myclobutanil 10% WP (or Azoxystrobin 23% SC)", "type": "Systemic Fungicide", "dosage": "0.4 g/L (or 1.0 mL/L) water", "interval": "Every 10–12 days", "target": "Cucurbit Powdery Mildew"},
                {"name": "Wettable Sulfur 80% WP (low dose)", "type": "Contact Fungicide", "dosage": "1.5 g/L water", "interval": "Every 10 days", "target": "Surface mildew (check cultivar sulfur sensitivity first)"},
            ],
            "organic": "Potassium Bicarbonate (5 g/L) or Neem Oil (3 mL/L)",
            "safety": "Note: some melon cultivars show phytotoxicity to sulfur—test small patch first.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Chlorothalonil 75% WP (or Mancozeb 75% WP)", "type": "Protectant Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10 days", "target": "Foliar rust & anthracnose"},
            ],
            "organic": "Copper Oxychloride (2 g/L)",
            "safety": "Spray late evening after bee pollination finishes.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Copper Oxychloride 50% WP", "type": "Bactericide / Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Angular Leaf Spot & Anthracnose"},
                {"name": "Azoxystrobin + Difenoconazole SC", "type": "Systemic Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 12 days", "target": "Target & Cercospora Spot"},
            ],
            "organic": "Bacillus subtilis + Mulch barrier",
            "safety": "Avoid overhead sprinkling onto vines.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Acetamiprid 20% SP (or Imidacloprid 17.8% SL)", "type": "Vector Insecticide", "dosage": "0.3 g/L (or 0.4 mL/L) water", "interval": "Pre-flowering / evening only", "target": "Aphids & Whiteflies transmitting Mosaic Viruses"},
            ],
            "organic": "Silver reflective mulch + Neem Oil (3 mL/L) + Yellow sticky traps",
            "safety": "CRITICAL: Cucurbits depend on honeybees for fruit set—never spray during morning bloom.",
        },
    },
    "General": {
        "Leaf Blight": {
            "items": [
                {"name": "Mancozeb 75% WP", "type": "Broad-Spectrum Contact Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–12 days", "target": "Fungal Leaf Blight lesions"},
                {"name": "Copper Oxychloride 50% WP", "type": "Bactericide + Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–14 days", "target": "Bacterial & fungal blight"},
            ],
            "organic": "Pseudomonas fluorescens (10 g/L) or Trichoderma viride (5 g/L)",
            "safety": "Select your specific crop above for exact crop-registered dosage & pre-harvest interval.",
        },
        "Powdery Mildew": {
            "items": [
                {"name": "Wettable Sulfur 80% WP", "type": "Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10–14 days", "target": "White powdery fungal colonies"},
                {"name": "Hexaconazole 5% EC (or Myclobutanil 10% WP)", "type": "Systemic Fungicide", "dosage": "1.0 mL/L (or 0.4 g/L) water", "interval": "Every 14 days", "target": "Persistent powdery mildew"},
            ],
            "organic": "Neem Oil 1500 ppm (3 mL/L) or Potassium Bicarbonate (5 g/L)",
            "safety": "Avoid sulfur application when temperatures exceed 34°C.",
        },
        "Leaf Rust": {
            "items": [
                {"name": "Propiconazole 25% EC", "type": "Systemic Triazole Fungicide", "dosage": "1.0 mL/L water", "interval": "Every 14 days", "target": "Orange/cinnamon rust pustules"},
                {"name": "Mancozeb 75% WP", "type": "Protectant Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10–12 days", "target": "Prevent spore germination"},
            ],
            "organic": "Wettable Sulfur 80% WP (2 g/L)",
            "safety": "Spray both upper and lower leaf surfaces thoroughly.",
        },
        "Leaf Spot": {
            "items": [
                {"name": "Carbendazim 12% + Mancozeb 63% WP", "type": "Systemic + Contact Fungicide", "dosage": "2.0 g/L water", "interval": "Every 10–14 days", "target": "Cercospora / Alternaria Leaf Spot"},
                {"name": "Copper Oxychloride 50% WP", "type": "Bactericide + Fungicide", "dosage": "2.5 g/L water", "interval": "Every 10 days", "target": "Bacterial leaf spot"},
            ],
            "organic": "Neem Oil (3 mL/L) + Copper Soap spray",
            "safety": "Remove heavily spotted lower leaves before spraying.",
        },
        "Yellow Mosaic / Chlorosis": {
            "items": [
                {"name": "Imidacloprid 17.8% SL", "type": "Systemic Vector Insecticide", "dosage": "0.4 mL/L water", "interval": "Every 14 days if whiteflies/aphids present", "target": "Sap-sucking virus vectors"},
                {"name": "Thiamethoxam 25% WG", "type": "Systemic Vector Insecticide", "dosage": "0.3 g/L water", "interval": "Rotate with Imidacloprid", "target": "Whiteflies, aphids & leafhoppers"},
            ],
            "organic": "Yellow sticky traps + Neem Oil (3 mL/L) + Chelated Micronutrients (Zn/Fe/Mg)",
            "safety": "Confirm insect vectors are present before using insecticide; spray in evening to protect bees.",
        },
    },
}


def get_crop_pesticide_plan(crop_name: str, disease_label: str) -> dict:
    """Return crop-specific pesticide recommendations for the detected disease."""
    clean_crop = (crop_name or "").strip()
    if not clean_crop or clean_crop == "General / Auto-Detect":
        profile_key = "General"
        display_crop = "General Crops"
        is_generic = True
    elif clean_crop in _DISEASE_PESTICIDE_PROFILES:
        profile_key = clean_crop
        display_crop = clean_crop
        is_generic = False
    elif clean_crop in _PULSE_CROPS:
        profile_key = "Pulses"
        display_crop = clean_crop
        is_generic = False
    elif clean_crop in _CUCURBIT_CROPS:
        profile_key = "Cucurbits"
        display_crop = clean_crop
        is_generic = False
    else:
        profile_key = "General"
        display_crop = clean_crop
        is_generic = True

    if disease_label == "Healthy":
        return {
            "crop": display_crop,
            "is_generic": is_generic,
            "pesticides": [
                {
                    "name": "No Chemical Pesticide Required",
                    "type": "Preventive Bio-Care Only",
                    "dosage": "Neem Oil 1500 ppm (2–3 mL/L water) optional every 21 days",
                    "interval": "Preventive monitoring only",
                    "target": "General pest deterrence on healthy foliage",
                }
            ],
            "organic": f"Maintain soil Trichoderma viride & balanced NPK nutrition for {display_crop}.",
            "safety": "Avoid unnecessary preventive chemical sprays to protect beneficial insects.",
        }

    crop_map = _DISEASE_PESTICIDE_PROFILES.get(profile_key, _DISEASE_PESTICIDE_PROFILES["General"])
    plan = crop_map.get(disease_label, _DISEASE_PESTICIDE_PROFILES["General"].get(disease_label))

    return {
        "crop": display_crop,
        "is_generic": is_generic,
        "pesticides": plan["items"],
        "organic": plan["organic"],
        "safety": plan["safety"],
    }


def extract_leaf_features(image_input) -> tuple[np.ndarray, dict]:
    """
    Extract a 20-element color, lesion, and texture feature vector from a PIL Image
    or file path. Returns (feature_vector, diagnostic_metrics).
    """
    if isinstance(image_input, (str, os.PathLike)):
        pil_img = Image.open(image_input)
    else:
        pil_img = image_input

    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb = np.array(pil_img.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    # Identify plant tissue pixels (green, yellow, rust/orange, brown)
    plant_candidate = (
        ((h >= 22) & (h <= 98) & (s >= 25) & (v >= 25))
        | ((h >= 12) & (h < 22) & (s >= 35) & (v >= 35))
        | ((h >= 2) & (h < 12) & (s >= 45) & (v >= 30))
    ).astype(np.uint8)

    # Fill internal holes (e.g., white powdery patches or dark necrosis enclosed inside leaf)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    leaf_mask = cv2.morphologyEx(plant_candidate, cv2.MORPH_CLOSE, kernel)

    mask_fraction = float(np.mean(leaf_mask > 0))
    if mask_fraction < 0.08:
        # Fallback to central region if image is tightly cropped or pale/unusual
        fallback = np.zeros((256, 256), dtype=np.uint8)
        fallback[32:224, 32:224] = 1
        leaf_mask = fallback
        mask_bool = leaf_mask > 0
    else:
        mask_bool = leaf_mask > 0

    total_leaf_px = max(int(np.sum(mask_bool)), 1)

    h_leaf = h[mask_bool]
    s_leaf = s[mask_bool]
    v_leaf = v[mask_bool]

    # Excess Green index normalized to [-1, 2]
    exg = (2.0 * g - r - b) / 255.0
    exg_leaf = exg[mask_bool]

    healthy_green = (h_leaf >= 32) & (h_leaf <= 92) & (s_leaf >= 40) & (v_leaf >= 40)
    yellow_chlorosis = (h_leaf >= 18) & (h_leaf < 32) & (s_leaf >= 45) & (v_leaf >= 75)
    orange_rust = (h_leaf >= 4) & (h_leaf < 18) & (s_leaf >= 95) & (v_leaf >= 75)
    brown_blight = (h_leaf >= 3) & (h_leaf <= 24) & (s_leaf >= 30) & (v_leaf >= 25) & (v_leaf < 140)
    dark_necrosis = (v_leaf < 55)
    white_powdery = (s_leaf < 52) & (v_leaf > 160)

    healthy_ratio = float(np.mean(healthy_green))
    yellow_ratio = float(np.mean(yellow_chlorosis))
    orange_ratio = float(np.mean(orange_rust))
    brown_ratio = float(np.mean(brown_blight))
    dark_ratio = float(np.mean(dark_necrosis))
    white_ratio = float(np.mean(white_powdery))

    # Texture & lesion morphology on full 256x256 grayscale masked to leaf
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    laplacian_var = float(np.var(lap[mask_bool])) / 1000.0

    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.mean(edges[mask_bool] > 0))

    lesion_mask_2d = (
        (
            ((h >= 3) & (h <= 24) & (s >= 30) & (v >= 20) & (v < 145))
            | ((h >= 4) & (h < 18) & (s >= 95) & (v >= 75))
            | (v < 55)
        )
        & mask_bool
    ).astype(np.uint8)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(lesion_mask_2d, connectivity=8)
    spot_count = 0
    max_lesion_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if 8 <= area <= 450:
            spot_count += 1
        if area > max_lesion_area:
            max_lesion_area = area

    spot_count_norm = min(spot_count / 60.0, 2.0)
    large_blotch_ratio = float(max_lesion_area) / float(total_leaf_px)
    green_uniformity = float(1.0 / (1.0 + (np.std(g[mask_bool]) / 30.0)))
    disease_affected_ratio = min(
        yellow_ratio + orange_ratio + brown_ratio + dark_ratio + white_ratio, 1.0
    )

    features = np.array(
        [
            float(np.mean(h_leaf)),
            float(np.mean(s_leaf)),
            float(np.mean(v_leaf)),
            float(np.std(h_leaf)),
            float(np.std(s_leaf)),
            float(np.std(v_leaf)),
            float(np.mean(exg_leaf)),
            float(np.std(exg_leaf)),
            healthy_ratio,
            yellow_ratio,
            orange_ratio,
            brown_ratio,
            dark_ratio,
            white_ratio,
            laplacian_var,
            edge_density,
            spot_count_norm,
            large_blotch_ratio,
            green_uniformity,
            disease_affected_ratio,
        ],
        dtype=np.float32,
    )

    metrics = {
        "leaf_coverage_pct": round(mask_fraction * 100, 1),
        "healthy_green_pct": round(healthy_ratio * 100, 1),
        "affected_area_pct": round(disease_affected_ratio * 100, 1),
        "spot_count": spot_count,
    }
    return features, metrics


def load_disease_model():
    """Load and cache the trained disease detection model artifact."""
    global _DISEASE_ARTIFACT
    if _DISEASE_ARTIFACT is None:
        if not os.path.exists(DISEASE_MODEL_PATH):
            raise FileNotFoundError(
                f"Trained disease model not found at {DISEASE_MODEL_PATH}. "
                "Please run 'python train_disease_model.py' first."
            )
        _DISEASE_ARTIFACT = joblib.load(DISEASE_MODEL_PATH)
    return _DISEASE_ARTIFACT


def assess_severity(predicted_label: str, affected_pct: float) -> str:
    """Estimate infection severity from predicted class and affected leaf percentage."""
    if predicted_label == "Healthy":
        return "None"
    if affected_pct >= 28.0:
        return "High"
    if affected_pct >= 10.0:
        return "Moderate"
    return "Mild"


def predict_disease(image_input, crop_name: str = "") -> dict:
    """Predict leaf disease using the trained ML vision model and return full guidance."""
    artifact = load_disease_model()
    clf = artifact["model"]

    features, metrics = extract_leaf_features(image_input)
    X = features.reshape(1, -1)

    predicted_label = str(clf.predict(X)[0])
    probs = clf.predict_proba(X)[0]
    classes = [str(c) for c in clf.classes_]
    ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)

    confidence = round(float(ranked[0][1]) * 100, 2)
    alternatives = [
        {"disease": label, "confidence": round(float(prob) * 100, 2)}
        for label, prob in ranked[:3]
    ]

    info = DISEASE_KNOWLEDGE.get(
        predicted_label,
        {
            "display_name": predicted_label,
            "severity_default": "Moderate",
            "description": "Leaf visual abnormalities detected.",
            "causes": "Possible fungal, bacterial, or nutrient stress.",
            "treatment": ["Consult a local agronomist for targeted field inspection."],
            "prevention": "Maintain field hygiene and balanced nutrition.",
        },
    )

    severity = assess_severity(predicted_label, metrics["affected_area_pct"])
    crop_note = (
        f"Context crop selected: {crop_name}. "
        if crop_name and crop_name != "General / Auto-Detect"
        else ""
    )
    pesticide_plan = get_crop_pesticide_plan(crop_name, predicted_label)

    return {
        "predicted_disease": predicted_label,
        "display_name": info["display_name"],
        "confidence": confidence,
        "severity": severity,
        "alternatives": alternatives,
        "description": crop_note + info["description"],
        "causes": info["causes"],
        "treatment": info["treatment"],
        "prevention": info["prevention"],
        "pesticide_plan": pesticide_plan,
        "metrics": metrics,
        "model_accuracy": artifact.get("validation_accuracy"),
    }
