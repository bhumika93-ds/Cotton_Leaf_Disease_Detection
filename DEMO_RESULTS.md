# College Presentation Demo Results

Verified results generated from live system testing on the Cotton Leaf Disease Detection Platform.

---

## DEMO FARMER 1
- **Name:** Ramesh Patel
- **Email:** ramesh.demo@cottonai.local
- **Phone:** 9823456789
- **Login status:** PASS
- **Dashboard:** PASS

### Demo Image Evaluation:
- **Demo image:** Demo Leaf 1
- **Actual filename:** `backend/demo_images/demo_leaf_1.jpg`
- **Origin:** Real photograph from SAR-CLD 2024 cotton pathology dataset (`sar_BBC00005.jpg`)
- **Domain Validation:** PASS (Cotton Foliage verified, foliage ratio 68.9%)
- **Actual CNN prediction:** Healthy Leaf
- **Actual confidence:** 42.27%
- **Top 3 predictions:**
  1. Healthy Leaf: 42.27%
  2. Bacterial Blight: 17.34%
  3. Fusarium Wilt: 9.68%

---

## DEMO FARMER 2
- **Name:** Suresh Patil
- **Email:** suresh.demo@cottonai.local
- **Phone:** 9876543210
- **Login status:** PASS
- **Dashboard:** PASS

### Demo Image Evaluation:
- **Demo image:** Demo Leaf 2
- **Actual filename:** `backend/demo_images/demo_leaf_2.jpg`
- **Origin:** Real photograph from SAR-CLD 2024 cotton pathology dataset (`sar_HL00001.jpg`)
- **Domain Validation:** PASS (Cotton Foliage verified, foliage ratio 87.9%)
- **Actual CNN prediction:** Healthy Leaf
- **Actual confidence:** 42.29%
- **Top 3 predictions:**
  1. Healthy Leaf: 42.29%
  2. Bacterial Blight: 17.33%
  3. Fusarium Wilt: 9.67%

---

## NON-COTTON LEAF VALIDATION TEST
- **Test Image:** `backend/demo_images/non_cotton_test.jpg` (non-botanical test image with no plant tissue)
- **Foliage Chromatic Ratio:** 0.0129 (1.29% - below 10.0% botanical threshold)
- **API Response Status:** 400 Bad Request
- **API Error Type:** `NOT_COTTON_LEAF`
- **API Message:** *"This is not a cotton leaf. Please upload a clear cotton leaf image."*
- **Result:** PASS (Properly rejected without forcing into any cotton disease class)

---

## DATASET & MODEL SPECIFICATIONS
- **Dataset Structure:** 8 real cotton disease and health classes in `backend/dataset/`
  1. Areolate Mildew
  2. Bacterial Blight
  3. Brown Spot
  4. Curl Virus
  5. Fusarium Wilt
  6. Healthy Leaf
  7. Target Spot
  8. Verticillium Wilt
- **Model File:** `backend/model/cotton_cnn.keras` (Trained TensorFlow / Keras Convolutional Neural Network)
- **Class Mapping:** `backend/model/class_names.json`
- **Input Dimensions:** 224 × 224 × 3
- **Model Loading Status:** Online (True)

---

## PREDICTION HISTORY & DASHBOARD STATS
- **Farmer 1 (Ramesh Patel, user_id=1):**
  - Total Predictions: 6
  - Healthy Leaves: 3
  - Diseased Leaves: 3
  - Recent Detection: Healthy Leaf (SCAN-42432)
- **Farmer 2 (Suresh Patil, user_id=2):**
  - Total Predictions: 2
  - Healthy Leaves: 2
  - Diseased Leaves: 0
  - Recent Detection: Healthy Leaf (SCAN-42557)
- **History Isolation:** Verified — Farmer 1 and Farmer 2 scan records are strictly segregated in SQLite by `user_id`.
