"""
model.py
--------
Loads the trained Random Forest crop recommendation model and provides
predictions, confidence scores, soil compatibility feedback, and detailed
agronomic guidance for each recommended crop.
"""

import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_model.pkl")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

SOIL_TYPES = [
    "Alluvial Soil",
    "Black Soil",
    "Red Soil",
    "Clay Loam",
    "Sandy Loam",
    "Loamy Soil",
    "Laterite Soil",
    "Peaty Soil",
]

CROP_KNOWLEDGE = {
    "rice": {
        "display_name": "Rice",
        "description": (
            "Rice is a staple cereal grain crop that thrives in warm, humid climates "
            "with abundant water availability and nutrient-rich soils."
        ),
        "preferred_soils": ["Clay Loam", "Alluvial Soil", "Loamy Soil"],
        "suitable_soil": (
            "Fertile clay loam, alluvial, or silty soils with high water-holding "
            "capacity and optimal pH between 5.5 and 7.0."
        ),
        "climate": (
            "Warm and humid tropical/subtropical climate (20°C–35°C) with high "
            "humidity (75%–90%) and substantial rainfall (150–300 mm/month during growth)."
        ),
        "suggestions": [
            "Maintain 2–5 cm standing water during vegetative growth and drain before harvest.",
            "Apply nitrogen in split doses (basal, active tillering, and panicle initiation).",
            "Use certified disease-resistant paddy varieties and monitor for stem borer or blast.",
        ],
    },
    "maize": {
        "display_name": "Maize",
        "description": (
            "Maize (corn) is a versatile, high-yielding cereal crop suited to a wide "
            "range of agro-climatic zones for food, feed, and industrial use."
        ),
        "preferred_soils": ["Loamy Soil", "Alluvial Soil", "Sandy Loam", "Red Soil"],
        "suitable_soil": (
            "Well-drained, deep fertile loamy or alluvial soils rich in organic matter "
            "with pH 5.5–7.5; avoid waterlogging."
        ),
        "climate": (
            "Warm weather crop growing best at 18°C–27°C with moderate humidity "
            "(55%–75%) and 60–110 mm well-distributed rainfall."
        ),
        "suggestions": [
            "Ensure proper field drainage because maize is sensitive to standing water.",
            "Side-dress nitrogen at knee-high and tasseling stages for optimal cob filling.",
            "Adopt ridge-and-furrow planting and scout early for fall armyworm.",
        ],
    },
    "chickpea": {
        "display_name": "Chickpea",
        "description": (
            "Chickpea is a protein-rich cool-season pulse crop that fixes atmospheric "
            "nitrogen and improves soil fertility for subsequent crops."
        ),
        "preferred_soils": ["Loamy Soil", "Sandy Loam", "Black Soil"],
        "suitable_soil": (
            "Well-drained sandy loam to medium black soils with neutral to slightly "
            "alkaline pH (6.0–8.0)."
        ),
        "climate": (
            "Cool, dry climate (17°C–25°C) with low humidity (15%–40%) and light "
            "rainfall (60–95 mm)."
        ),
        "suggestions": [
            "Treat seeds with Rhizobium and Trichoderma before sowing to boost nodulation.",
            "Avoid excessive irrigation during flowering to prevent vegetative overgrowth.",
            "Monitor pods for Helicoverpa pod borer using pheromone traps.",
        ],
    },
    "kidneybeans": {
        "display_name": "Kidney Beans",
        "description": (
            "Kidney beans are nutritious leguminous pulses prized for high protein "
            "and mineral content, suitable for cool highland or mild seasons."
        ),
        "preferred_soils": ["Loamy Soil", "Sandy Loam", "Alluvial Soil"],
        "suitable_soil": (
            "Light, well-drained loamy or sandy loam soils rich in organic matter "
            "with pH 5.5–6.8."
        ),
        "climate": (
            "Mild temperate conditions (15°C–24°C) with low-to-moderate humidity "
            "and moderate rainfall (60–150 mm)."
        ),
        "suggestions": [
            "Avoid saline or poorly drained soils; ensure good aeration around roots.",
            "Apply starter phosphorus and potassium at sowing to support root development.",
            "Provide timely weeding during the first 35 days after emergence.",
        ],
    },
    "pigeonpeas": {
        "display_name": "Pigeon Peas",
        "description": (
            "Pigeon pea (arhar/tur) is a hardy, deep-rooted legume crop well adapted "
            "to rainfed agriculture and intercropping systems."
        ),
        "preferred_soils": ["Black Soil", "Red Soil", "Loamy Soil", "Alluvial Soil"],
        "suitable_soil": (
            "Deep, well-drained black cotton, red loam, or alluvial soils with pH 5.0–7.5."
        ),
        "climate": (
            "Warm tropical/subtropical climate (20°C–36°C) tolerating moderate humidity "
            "and rainfall between 90 and 190 mm."
        ),
        "suggestions": [
            "Intercrop with short-duration pulses or cereals to maximize land productivity.",
            "Ensure good surface drainage to prevent Phytophthora blight.",
            "Nip apical buds at 45–50 days in vigorous stands to promote branching.",
        ],
    },
    "mothbeans": {
        "display_name": "Moth Beans",
        "description": (
            "Moth bean is an extremely drought-tolerant arid-zone pulse crop ideal for "
            "low-rainfall regions and soil erosion control."
        ),
        "preferred_soils": ["Sandy Loam", "Red Soil", "Loamy Soil"],
        "suitable_soil": (
            "Light sandy to sandy loam soils with good drainage and wide pH tolerance (5.0–8.5)."
        ),
        "climate": (
            "Hot and dry arid to semi-arid climate (24°C–35°C) with low rainfall (30–75 mm)."
        ),
        "suggestions": [
            "Requires minimal irrigation; sow immediately after onset of monsoon showers.",
            "Use low seed rate and wide spacing in moisture-scarce fields.",
            "Apply minimal basal nitrogen; prioritize phosphorus for strong root establishment.",
        ],
    },
    "mungbean": {
        "display_name": "Mung Bean",
        "description": (
            "Mung bean (green gram) is a fast-maturing, nitrogen-fixing pulse crop "
            "widely grown in summer and monsoon rotations."
        ),
        "preferred_soils": ["Loamy Soil", "Sandy Loam", "Alluvial Soil"],
        "suitable_soil": (
            "Well-drained loamy to sandy loam soils with neutral pH (6.2–7.5)."
        ),
        "climate": (
            "Warm humid conditions (25°C–32°C) with high humidity (75%–90%) and "
            "moderate rainfall (35–65 mm)."
        ),
        "suggestions": [
            "Harvest pods synchronously when 80% mature to avoid shattering losses.",
            "Use yellow mosaic virus-resistant varieties and control whitefly vectors early.",
            "Apply foliar potassium or DAP spray at pre-flowering for higher pod set.",
        ],
    },
    "blackgram": {
        "display_name": "Black Gram",
        "description": (
            "Black gram (urad bean) is a valuable short-duration pulse crop that enriches "
            "soil nitrogen and fits seamlessly between cereal crops."
        ),
        "preferred_soils": ["Black Soil", "Clay Loam", "Loamy Soil"],
        "suitable_soil": (
            "Heavy black cotton or clay loam soils with good moisture retention and pH 6.5–7.8."
        ),
        "climate": (
            "Warm and moderately humid climate (25°C–35°C) with 60–80 mm rainfall."
        ),
        "suggestions": [
            "Avoid water stagnation during early vegetative stages.",
            "Inoculate seeds with Rhizobium culture and phosphate-solubilizing bacteria.",
            "Protect against powdery mildew and yellow mosaic during humid spells.",
        ],
    },
    "lentil": {
        "display_name": "Lentil",
        "description": (
            "Lentil is a cool-season, nutrient-dense legume crop valued for dietary "
            "protein and adaptability to residual soil moisture."
        ),
        "preferred_soils": ["Alluvial Soil", "Loamy Soil", "Clay Loam"],
        "suitable_soil": (
            "Light-to-medium textured alluvial or loamy soils with pH 6.0–7.8."
        ),
        "climate": (
            "Cool growing temperatures (18°C–28°C) with moderate humidity and light "
            "rainfall (35–55 mm)."
        ),
        "suggestions": [
            "Sow on conserved soil moisture or provide one light irrigation at pod filling.",
            "Apply sulfur alongside phosphorus to enhance protein synthesis.",
            "Keep fields weed-free during the first 40 days for maximum yield.",
        ],
    },
    "pomegranate": {
        "display_name": "Pomegranate",
        "description": (
            "Pomegranate is a high-value perennial fruit crop known for drought "
            "hardiness, antioxidant-rich fruit, and strong market demand."
        ),
        "preferred_soils": ["Loamy Soil", "Alluvial Soil", "Black Soil", "Red Soil"],
        "suitable_soil": (
            "Deep loamy to alluvial soils with good drainage and pH 5.5–7.5."
        ),
        "climate": (
            "Semi-arid to subtropical climate (18°C–30°C) with dry air during fruiting "
            "and moderate rainfall (~100–120 mm)."
        ),
        "suggestions": [
            "Use drip irrigation and mulching to regulate moisture and prevent fruit cracking.",
            "Prune regularly to maintain an open canopy and balanced fruit load.",
            "Apply micronutrients (boron and zinc) to improve fruit color and rind quality.",
        ],
    },
    "banana": {
        "display_name": "Banana",
        "description": (
            "Banana is a fast-growing tropical fruit crop delivering high biomass and "
            "year-round commercial returns under intensive nutrient care."
        ),
        "preferred_soils": ["Alluvial Soil", "Loamy Soil", "Clay Loam"],
        "suitable_soil": (
            "Deep, rich, well-drained alluvial or clay loam soils with high organic "
            "matter and pH 5.5–7.0."
        ),
        "climate": (
            "Warm tropical humid climate (25°C–32°C) with 75%–85% humidity and "
            "consistent moisture (90–120 mm+)."
        ),
        "suggestions": [
            "Provide heavy potassium and nitrogen fertilization via fertigation or split doses.",
            "Use tissue-cultured disease-free suckers and prop heavy bunches against wind.",
            "Maintain consistent soil moisture without waterlogging to prevent Panama wilt.",
        ],
    },
    "mango": {
        "display_name": "Mango",
        "description": (
            "Mango is a premier tropical orchard fruit tree prized for deep root "
            "resilience, longevity, and high-value seasonal harvests."
        ),
        "preferred_soils": ["Alluvial Soil", "Red Soil", "Laterite Soil", "Loamy Soil"],
        "suitable_soil": (
            "Deep, well-drained alluvial, red loamy, or lateritic soils with pH 5.5–7.5."
        ),
        "climate": (
            "Tropical to subtropical climate (24°C–36°C) with distinct dry season before "
            "flowering and moderate rainfall (85–110 mm)."
        ),
        "suggestions": [
            "Withhold irrigation prior to flowering to encourage uniform panicle emergence.",
            "Prune crowded inner branches after harvest for sunlight penetration.",
            "Manage mango hoppers and powdery mildew during early flowering.",
        ],
    },
    "grapes": {
        "display_name": "Grapes",
        "description": (
            "Grapes are high-value perennial vine crops used for fresh table consumption, "
            "raisins, and juice production with intensive canopy management."
        ),
        "preferred_soils": ["Sandy Loam", "Loamy Soil", "Red Soil", "Black Soil"],
        "suitable_soil": (
            "Well-drained sandy loam to medium black soils rich in phosphorus and "
            "potassium with pH 5.5–7.0."
        ),
        "climate": (
            "Warm, dry ripening climate with temperatures between 15°C and 38°C, low "
            "rain during harvest, and controlled irrigation."
        ),
        "suggestions": [
            "Train vines on trellises (Y-trellis or bower) for airflow and disease control.",
            "Balance pruning and cluster thinning to improve berry size and Brix levels.",
            "Monitor closely for downy and powdery mildew during humid evenings.",
        ],
    },
    "watermelon": {
        "display_name": "Watermelon",
        "description": (
            "Watermelon is a fast-growing cucurbit fruit crop thriving in warm sunny "
            "conditions with rich potassium and sandy-loam drainage."
        ),
        "preferred_soils": ["Sandy Loam", "Alluvial Soil", "Loamy Soil"],
        "suitable_soil": (
            "Warm, well-drained sandy loam or river-bed alluvial soils with pH 6.0–7.0."
        ),
        "climate": (
            "Warm, sunny climate (24°C–32°C) with moderate humidity and light rainfall (40–60 mm)."
        ),
        "suggestions": [
            "Use raised beds with plastic mulch and drip irrigation for sweeter fruit.",
            "Ensure adequate bee pollination during flowering for uniform fruit set.",
            "Reduce watering 7–10 days before harvest to concentrate fruit sugars.",
        ],
    },
    "muskmelon": {
        "display_name": "Muskmelon",
        "description": (
            "Muskmelon is a short-duration warm-season fruit crop favored for rapid "
            "returns in river-bed and irrigated sandy-loam fields."
        ),
        "preferred_soils": ["Sandy Loam", "Loamy Soil", "Alluvial Soil"],
        "suitable_soil": (
            "Loose, fertile sandy loam or well-drained loam soils with pH 6.0–7.0."
        ),
        "climate": (
            "Hot, sunny weather (26°C–34°C) with low rainfall (20–35 mm) and dry "
            "ripening conditions."
        ),
        "suggestions": [
            "Avoid overhead irrigation during fruit maturation to prevent fruit rot.",
            "Apply potassium-rich fertilizer at flowering and fruit enlargement stages.",
            "Harvest at full-slip stage for peak aroma and market quality.",
        ],
    },
    "apple": {
        "display_name": "Apple",
        "description": (
            "Apple is a temperate pome fruit crop requiring winter chilling hours and "
            "well-aerated hillside soils for crisp fruit quality."
        ),
        "preferred_soils": ["Loamy Soil", "Sandy Loam", "Clay Loam"],
        "suitable_soil": (
            "Deep, well-drained loamy soils rich in organic matter with pH 5.5–6.8."
        ),
        "climate": (
            "Temperate climate (18°C–24°C summer, cold winter chilling) with high "
            "humidity and 100–130 mm seasonal precipitation."
        ),
        "suggestions": [
            "Plant compatible pollinizer varieties alongside main cultivars for fruit set.",
            "Practice annual winter pruning to balance fruiting spurs and light access.",
            "Apply calcium sprays during fruit development to prevent bitter pit.",
        ],
    },
    "orange": {
        "display_name": "Orange",
        "description": (
            "Orange is an important citrus orchard crop valued for vitamin C-rich fruit "
            "and adaptability to subtropical and tropical climates."
        ),
        "preferred_soils": ["Loamy Soil", "Alluvial Soil", "Red Soil", "Sandy Loam"],
        "suitable_soil": (
            "Deep, well-drained loamy or alluvial soils free of high water tables, pH 6.0–7.5."
        ),
        "climate": (
            "Mild tropical to subtropical climate (15°C–35°C) with high humidity "
            "and 100–120 mm rainfall."
        ),
        "suggestions": [
            "Avoid root collar waterlogging; irrigate via ring-basin or drip systems.",
            "Supplement zinc, iron, and magnesium to prevent citrus leaf chlorosis.",
            "Control citrus psylla and aphids early to protect against greening disease.",
        ],
    },
    "papaya": {
        "display_name": "Papaya",
        "description": (
            "Papaya is a fast-fruiting tropical crop capable of producing harvests within "
            "9–10 months of planting under frost-free, well-drained conditions."
        ),
        "preferred_soils": ["Loamy Soil", "Alluvial Soil", "Sandy Loam"],
        "suitable_soil": (
            "Rich, well-drained sandy loam or alluvial soils with pH 6.0–7.0; strictly "
            "intolerant of standing water."
        ),
        "climate": (
            "Warm frost-free tropical climate (22°C–38°C) with high humidity (80%–95%)."
        ),
        "suggestions": [
            "Plant on raised mounds or ridges so rainwater drains away from the stem.",
            "Provide balanced NPK plus boron every two months for continuous fruiting.",
            "Rogue out any plants showing papaya ringspot virus symptoms immediately.",
        ],
    },
    "coconut": {
        "display_name": "Coconut",
        "description": (
            "Coconut is a multipurpose coastal and humid-tropical palm crop supporting "
            "copra, oil, tender water, and coir industries."
        ),
        "preferred_soils": ["Sandy Loam", "Laterite Soil", "Alluvial Soil", "Peaty Soil"],
        "suitable_soil": (
            "Deep coastal sandy loam, alluvial, or well-drained lateritic soils with pH 5.5–7.0."
        ),
        "climate": (
            "Humid tropical climate (25°C–32°C) with high humidity (85%–100%) and "
            "abundant rainfall (130–230 mm)."
        ),
        "suggestions": [
            "Use organic mulching with coconut husks around palm basins to conserve moisture.",
            "Apply recommended potash and boron doses twice yearly for higher nut yield.",
            "Inspect crowns regularly for rhinoceros beetle and red palm weevil.",
        ],
    },
    "cotton": {
        "display_name": "Cotton",
        "description": (
            "Cotton is the world's leading natural fiber crop, flourishing in deep "
            "moisture-retentive soils and sunny boll-maturation weather."
        ),
        "preferred_soils": ["Black Soil", "Alluvial Soil", "Clay Loam"],
        "suitable_soil": (
            "Deep black cotton soil (vertisols) or fertile alluvial loam with pH 6.0–8.0."
        ),
        "climate": (
            "Warm climate (22°C–32°C) with moderate rainfall (60–100 mm) and plenty of "
            "sunshine during boll opening."
        ),
        "suggestions": [
            "Avoid excessive late-season nitrogen to prevent rank growth and boll rot.",
            "Use integrated pest management (pheromone traps, sticky traps) for bollworms.",
            "Ensure good drainage during heavy rains and irrigate critically at flowering.",
        ],
    },
    "jute": {
        "display_name": "Jute",
        "description": (
            "Jute is a fast-growing bast fiber crop cultivated in warm, humid river deltas "
            "for biodegradable packaging, textiles, and eco-products."
        ),
        "preferred_soils": ["Alluvial Soil", "Clay Loam", "Loamy Soil"],
        "suitable_soil": (
            "Deep, fertile alluvial loam soils replenished by seasonal river silt, pH 6.0–7.5."
        ),
        "climate": (
            "Hot and humid monsoon climate (24°C–34°C) with 70%–90% humidity and "
            "150–200 mm rainfall."
        ),
        "suggestions": [
            "Sow in line spacing for easier weeding and uniform tall stem growth.",
            "Harvest at small-pod stage (120 days) for optimal fiber strength and luster.",
            "Ret harvested bundles in clean, slow-moving water for bright fiber quality.",
        ],
    },
    "coffee": {
        "display_name": "Coffee",
        "description": (
            "Coffee is a high-value shade-tolerant plantation crop thriving on well-drained "
            "tropical highlands with rich organic forest soils."
        ),
        "preferred_soils": ["Laterite Soil", "Red Soil", "Loamy Soil"],
        "suitable_soil": (
            "Deep, porous, humus-rich lateritic or volcanic red loam soils with pH 6.0–7.0."
        ),
        "climate": (
            "Mild tropical highland climate (20°C–28°C) with 50%–75% humidity, "
            "filtered shade, and 115–200 mm rainfall."
        ),
        "suggestions": [
            "Maintain two-tier shade trees to buffer heat stress and preserve moisture.",
            "Prune bushes after harvest to encourage healthy bearing wood.",
            "Apply organic compost and lime if pH drops below 5.5, and monitor for coffee berry borer.",
        ],
    },
}

_MODEL_ARTIFACT = None


def load_model_artifact():
    """Load and cache the trained ML model artifact from disk."""
    global _MODEL_ARTIFACT
    if _MODEL_ARTIFACT is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Please run 'python train_model.py' first."
            )
        _MODEL_ARTIFACT = joblib.load(MODEL_PATH)
    return _MODEL_ARTIFACT


def get_crop_details(crop_key: str, selected_soil_type: str = "") -> dict:
    """Return agronomic details and soil compatibility feedback for a crop."""
    key = crop_key.strip().lower()
    info = CROP_KNOWLEDGE.get(
        key,
        {
            "display_name": crop_key.title(),
            "description": f"{crop_key.title()} is suitable for the entered soil and climate parameters.",
            "preferred_soils": ["Loamy Soil"],
            "suitable_soil": "Well-drained fertile loamy soil with balanced nutrients.",
            "climate": "Moderate temperature and balanced seasonal rainfall.",
            "suggestions": [
                "Conduct a local soil test before sowing to fine-tune NPK dosage.",
                "Maintain balanced irrigation and integrated pest monitoring.",
            ],
        },
    )

    preferred = info.get("preferred_soils", [])
    soil_match = "Optimal Match"
    soil_note = ""
    if selected_soil_type:
        if selected_soil_type in preferred:
            soil_match = "Highly Compatible"
            soil_note = (
                f"Your selected soil type ({selected_soil_type}) is an ideal match "
                f"for {info['display_name']}."
            )
        else:
            soil_match = "Requires Amendment"
            soil_note = (
                f"Your selected soil ({selected_soil_type}) can support "
                f"{info['display_name']} with organic matter enrichment and proper "
                f"drainage; preferred soils are {', '.join(preferred)}."
            )

    return {
        "display_name": info["display_name"],
        "description": info["description"],
        "suitable_soil": info["suitable_soil"],
        "preferred_soils": preferred,
        "soil_match": soil_match,
        "soil_note": soil_note,
        "climate": info["climate"],
        "suggestions": info["suggestions"],
    }


def predict_crop(
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    soil_type: str = "",
) -> dict:
    """Predict the best crop and confidence score using the trained ML model."""
    artifact = load_model_artifact()
    clf = artifact["model"]
    feature_cols = artifact.get("feature_columns", FEATURE_COLUMNS)

    input_df = pd.DataFrame(
        [[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]],
        columns=feature_cols,
    )

    predicted_label = str(clf.predict(input_df)[0]).strip().lower()

    confidence = None
    alternatives = []
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(input_df)[0]
        classes = [str(c).strip().lower() for c in clf.classes_]
        ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
        confidence = round(float(ranked[0][1]) * 100, 2)
        alternatives = [
            {
                "crop": get_crop_details(label)["display_name"],
                "raw_label": label,
                "confidence": round(float(prob) * 100, 2),
            }
            for label, prob in ranked[:3]
        ]

    details = get_crop_details(predicted_label, selected_soil_type=soil_type)

    return {
        "raw_crop": predicted_label,
        "recommended_crop": details["display_name"],
        "confidence": confidence,
        "alternatives": alternatives,
        "description": details["description"],
        "suitable_soil": details["suitable_soil"],
        "soil_match": details["soil_match"],
        "soil_note": details["soil_note"],
        "climate": details["climate"],
        "suggestions": details["suggestions"],
        "model_accuracy": artifact.get("validation_accuracy"),
    }
