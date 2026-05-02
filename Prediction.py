#Predicting thingy
import numpy as np
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import re
import sys
from PIL import Image
from tensorflow import keras

CSV_PATH    = 'raw_flora_text_data_1_.csv'
MODEL_PATH  = 'best_plant_cnn.keras'
NAMES_PATH  = 'class_names.pkl'

cnnMdl     = keras.models.load_model(MODEL_PATH)
CLASS_NAMES = joblib.load(NAMES_PATH)
df_plants   = pd.read_csv(CSV_PATH)

AYURVEDIC_DB = {
    "nyctanthes arbor-tristis": {
        "diseases": ["Malaria","Arthritis","Sciatica","Fever","Constipation"],
        "uses": "Leaves used as antiparasitic. Bark decoction reduces fever and joint pain."
    },
    "ficus auriculata": {
        "diseases": ["Diabetes","Dysentery","Skin Diseases","Liver Disorders"],
        "uses": "Fruit and bark control blood sugar. Bark decoction treats digestive issues."
    },
    "basella alba": {
        "diseases": ["Constipation","Anaemia","Inflammation","Skin Problems"],
        "uses": "Rich in iron and folate. Mucilaginous leaves act as laxative."
    },
    "citrus limon": {
        "diseases": ["Scurvy","Indigestion","Fever","Kidney Stones","Throat Infection"],
        "uses": "High Vitamin C boosts immunity. Antibacterial for throat infections."
    },
    "moringa oleifera": {
        "diseases": ["Malnutrition","Diabetes","High Blood Pressure","Joint Pain","Anemia"],
        "uses": "Called miracle tree in Ayurveda. Contains all essential amino acids."
    },
    "amaranthus viridis": {
        "diseases": ["Fever","Constipation","Anaemia","Skin Disorders"],
        "uses": "Leaves used as antifever. High iron content treats anaemia."
    },
    "pongamia pinnata": {
        "diseases": ["Skin Diseases","Rheumatism","Ulcers","Piles","Wounds"],
        "uses": "Seed oil for skin infections. Leaves used as wound dressing."
    },
    "mangifera indica": {
        "diseases": ["Diarrhea","Anemia","Scurvy","Digestive Problems"],
        "uses": "Bark for dental hygiene. Leaves regulate blood sugar."
    },
    "piper betle": {
        "diseases": ["Bad Breath","Cough","Indigestion","Wounds","Bronchitis"],
        "uses": "Strong antimicrobial properties. Used in respiratory remedies."
    },
    "carissa carandas": {
        "diseases": ["Fever","Diarrhea","Stomach Pain","Scurvy"],
        "uses": "Roots relieve fever and pain. Fruit rich in Vitamin C."
    },
    "ocimum tenuiflorum": {
        "diseases": ["Common Cold","Fever","Stress","Respiratory Problems","Diabetes"],
        "uses": "Sacred plant in Ayurveda. Treats respiratory infections."
    },
    "psidium guajava": {
        "diseases": ["Diarrhea","Dysentery","Dengue","Diabetes","Toothache"],
        "uses": "Leaves are antidiarrheal. Boosts platelet count in dengue."
    },
    "syzygium jambos": {
        "diseases": ["Diabetes","Fever","Brain Disorders","Diarrhea"],
        "uses": "Seeds lower blood sugar. Bark decoction for diarrhea."
    },
    "alpinia galanga": {
        "diseases": ["Rheumatism","Skin Diseases","Bronchitis","Nausea"],
        "uses": "Rhizome key in Unani medicine. Anti-inflammatory for arthritis."
    },
    "jasminum": {
        "diseases": ["Eye Problems","Skin Diseases","Fever","Headache","Anxiety"],
        "uses": "Flowers used in aromatherapy. Leaf paste for eye inflammation."
    },
    "tabernaemontana divaricata": {
        "diseases": ["Eye Disorders","Fever","Headache","Skin Infections"],
        "uses": "Latex applied to eyes. Roots for toothache and headache."
    },
    "azadirachta indica": {
        "diseases": ["Malaria","Skin Diseases","Dental Problems","Diabetes","Fever"],
        "uses": "Every part used medicinally. Strong antimicrobial and antifungal."
    },
    "punica granatum": {
        "diseases": ["Diarrhea","Dysentery","Intestinal Worms","Heart Disease"],
        "uses": "Bark expels intestinal worms. Fruit rich in antioxidants."
    },
    "santalum album": {
        "diseases": ["Urinary Infections","Skin Diseases","Fever","Anxiety"],
        "uses": "Paste for skin cooling. Oil for aromatherapy."
    },
    "ficus religiosa": {
        "diseases": ["Asthma","Diabetes","Diarrhea","Epilepsy","Skin Diseases"],
        "uses": "Bark treats asthma and diabetes. Fruit used as laxative."
    },
    "mentha": {
        "diseases": ["Indigestion","Headache","Nausea","Irritable Bowel","Cold"],
        "uses": "Menthol cools and relieves pain. Good for IBS."
    },
    "trigonella foenum-graecum": {
        "diseases": ["Diabetes","High Cholesterol","Inflammation","Digestive Problems"],
        "uses": "Seeds lower blood sugar and cholesterol."
    },
    "artocarpus heterophyllus": {
        "diseases": ["Skin Diseases","Fever","Digestive Problems","Diabetes"],
        "uses": "Root for fever. Fruit for digestive disorders."
    },
    "muntingia calabura": {
        "diseases": ["Headache","Fever","Muscle Pain","Abdominal Cramps"],
        "uses": "Leaves antispasmodic and antipyretic."
    },
    "hibiscus rosa-sinensis": {
        "diseases": ["Hair Fall","High Blood Pressure","Liver Disease","Fever"],
        "uses": "Flowers promote hair growth. Lowers BP and cholesterol."
    },
    "murraya koenigii": {
        "diseases": ["Diabetes","Hair Loss","Diarrhea","Nausea","Anaemia"],
        "uses": "Leaves rich in antioxidants. Regulates blood glucose."
    },
    "plectranthus amboinicus": {
        "diseases": ["Cough","Sore Throat","Fever","Skin Infections","Headache"],
        "uses": "Leaves used as expectorant. Strongly antiseptic."
    },
    "nerium oleander": {
        "diseases": ["Skin Diseases","Leprosy","Dandruff","Boils"],
        "uses": "External use only — toxic if ingested."
    },
    "syzygium cumini": {
        "diseases": ["Diabetes","Diarrhea","Dysentery","Liver Problems"],
        "uses": "Seeds powdered for diabetes. Fruit juice for digestion."
    },
    "brassica juncea": {
        "diseases": ["Arthritis","Chest Congestion","Digestive Issues","Fever"],
        "uses": "Mustard oil for joint massage. Seeds as digestive stimulant."
    }
}

def matchKey(name):
    nl = re.sub(r"\s*\(.*?\)", "", name.lower()).strip()
    for k in AYURVEDIC_DB:
        if k in nl or nl in k:
            return k
    for k in AYURVEDIC_DB:
        for part in nl.split():
            if len(part) > 4 and part in k:
                return k
    return None

def fetchPlantData(plantName):
    row = None
    for _, r in df_plants.iterrows():
        sn = str(r["Scientific_Name"]).lower()
        if plantName.lower() in sn or sn in plantName.lower():
            row = r
            break
    if row is None:
        return {"scientific_name": plantName, "description": "Not in CSV.",
                "diseases": ["N/A"], "uses": "No data."}
    txt = str(row.get("Cleaned_Text_For_RAG", ""))
    if txt == "nan" or not txt.strip():
        txt = "No description available."
    cleaned = re.sub(r"==.*?==", "", txt.replace("\\n", " ")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > 600:
        cleaned = cleaned[:600] + "..."
    key      = matchKey(plantName)
    diseases = AYURVEDIC_DB[key]["diseases"] if key else ["See description"]
    uses     = AYURVEDIC_DB[key]["uses"]     if key else "Refer to description."
    return {"scientific_name": str(row["Scientific_Name"]),
            "description": cleaned, "diseases": diseases, "uses": uses}

imgPath  = sys.argv[1] if len(sys.argv) > 1 else input("Enter image path: ")
rawImg   = Image.open(imgPath).convert("RGB")
arr      = np.array(rawImg.resize((128, 128))) / 255.0
inp      = np.expand_dims(arr, axis=0)

proba    = cnnMdl.predict(inp, verbose=0)[0]
predIdx  = int(np.argmax(proba))
conf     = proba[predIdx] * 100
predName = CLASS_NAMES[predIdx]
info     = fetchPlantData(predName)

top5idx  = np.argsort(proba)[::-1][:5]
top5name = [CLASS_NAMES[i] for i in top5idx]
top5conf = [proba[i] * 100 for i in top5idx]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Ayurvedic Plant Identification",
             fontsize=13, fontweight='bold', color='#1b5e20')
axes[0].imshow(np.array(rawImg.resize((128, 128))))
axes[0].axis('off')
axes[0].set_title("Input Image")
axes[0].text(0.5, -0.06,
             f"Predicted: {predName}\nConfidence: {conf:.1f}%",
             transform=axes[0].transAxes, ha='center',
             fontsize=9, color='#1b5e20', fontweight='bold')
colors = ['#2e7d32' if i == 0 else '#a5d6a7' for i in range(5)]
axes[1].barh(top5name[::-1], top5conf[::-1], color=colors[::-1], edgecolor='white')
axes[1].set_xlabel("Confidence (%)")
axes[1].set_title("Top 5 Predictions", fontweight='bold')
axes[1].set_xlim(0, 110)
for i, val in enumerate(top5conf[::-1]):
    axes[1].text(val + 0.5, i, f'{val:.1f}%', va='center', fontsize=8)
axes[1].set_facecolor('#f9fbe7')
axes[1].grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('prediction_result.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "="*55)
print(f"  PLANT     : {info['scientific_name']}")
print(f"  CONFIDENCE: {conf:.2f}%")
print(f"\n  DESCRIPTION:\n  {info['description'][:300]}...")
print(f"\n  DISEASES IT TREATS:")
for d in info['diseases']:
    print(f"    - {d}")
print(f"\n  MEDICINAL USES:\n  {info['uses']}")
print("="*55)
