# Smart India Hackathon (SIH) — Presentation & Viva Companion Guide

**Project Title:** AI/ML-Based Integrated Heavy Rainfall Early Warning and Inundation Prediction System  
**Team Members:** P Manoj Kumar (1CR24AI081), Raghu Raman (1CR24AI097), Punith Yadav (1CR24AI092)

---

## 1. Team Presentation Strategy & Role Allocation

### Speaker 1: P Manoj Kumar (The Problem & Existing System Limitations)
- **Slide 1-3: Introduction & Problem Context**:
  - *"Honorable judges, rapid urban expansion has outpaced municipal drainage capacity across Indian metros. When heavy cloudbursts occur, rainfall water rapidly pools in underpasses and low-lying valleys, disrupting traffic, submerging vehicles, and risking human lives."*
- **Slide 4-5: Limitations of Current Approaches**:
  - *"Today, agencies like IMD issue district-wide or state-wide color alerts. While vital, these macro alerts do not answer the citizen's immediate question: 'Will my specific street or junction like Silk Board or Bellandur flood in the next 3 hours?' They lack hyperlocal integration of terrain elevation, slope, and localized drainage bottlenecks."*

### Speaker 2: Raghu Raman (AI/ML Architecture & Model Evaluation)
- **Slide 6-7: Proposed AI Solution & 2-Stage Pipeline**:
  - *"To bridge this gap, we designed an integrated 2-stage Machine Learning system. Stage 1 takes atmospheric observations (temperature, humidity, barometric pressure, wind speed, and cloud cover) to predict expected rainfall amount ($mm$) and the probability of an IMD Heavy Rain event ($\ge 64.5\text{ mm}$)."*
  - *"Stage 2 routes this predicted rainfall alongside topographical features (elevation above sea level, slope gradient, and historical repeat flood indicators) into a balanced Random Forest Classifier to categorize risk into Low, Moderate, or High."*
- **Slide 8: ML Rigor & Metrics**:
  - *"We evaluated our models beyond raw accuracy. Our rainfall regressor achieves an $R^2$ of **0.878** with an MAE of only **5.34 mm**. Our flood risk classifier achieves **93.67% overall accuracy**, a **93.08% Macro F1-score**, and an impressive **94% Recall on high-risk events**, ensuring critical flood threats are not missed."*

### Speaker 3: Punith Yadav (Live Dashboard Demonstration & System Capabilities)
- **Slide 9-10 & Live Demo: Dashboard & Interactive Map**:
  - *"Now, let us demonstrate the live working MVP running locally on Streamlit and Folium."*
  - *(Selects Monsoon Depression preset)*: *"Notice how a barometric pressure drop to 996 hPa immediately triggers a high rainfall forecast."*
  - *(Opens GIS Map)*: *"On our GIS map, valley depressions like Silk Board Junction turn RED, while elevated areas like Sadashivanagar remain GREEN under the exact same storm, proving our terrain-aware localization."*
  - *(Shows History Log)*: *"Every prediction is recorded in our SQLite database audit trail, complete with civic action advisories (such as deploying mobile pump units)."*

---

## 2. Anticipated Viva Questions & Winning Answers

### Q1: Why did you choose Random Forest instead of Deep Learning (like LSTM or CNN)?
> **Answer**:  
> *"For tabular meteorological and topographical data of this size, ensemble tree methods like Random Forest consistently outperform deep neural networks. Random Forest requires no complex hyperparameter searching, handles non-linear interactions between slope and elevation without vanishing gradients, does not overfit easily, and crucially provides built-in Gini feature importance for civic interpretability."*

### Q2: How did you prevent data leakage during preprocessing?
> **Answer**:  
> *"We strictly isolated our training and test sets using an 80/20 stratified split. We fitted our `StandardScaler` only on `X_train`, and then transformed `X_test`. This ensures no global mean or variance from unseen test data leaks into model training."*

### Q3: Why is Accuracy alone insufficient for flood risk classification?
> **Answer**:  
> *"In flood prediction, missing a severe flood event (a False Negative) is far more dangerous than predicting a false alarm (a False Positive). High-risk events are naturally rarer than dry days. If a model predicted 'No Flood' every day, it might achieve high accuracy while failing completely as an early warning system. That is why we evaluated Macro Recall (93.90%), Macro F1-score (93.08%), and plotted the full 3x3 Confusion Matrix."*

### Q4: How are the flood labels generated, and why is this scientifically valid for an MVP?
> **Answer**:  
> *"In India, municipal ward-level automated waterlogging depth sensor logs are rarely released as open datasets. Rather than inventing arbitrary values, our labels are computed using a physics-grounded rational runoff index combining precipitation runoff volume, elevation depression depth, and slope drainage resistance. We transparently document this limitation in our project documentation."*

### Q5: How easily can this system scale to other Indian cities?
> **Answer**:  
> *"The system is built on a scalable architecture. All station coordinates, elevations, and historical vulnerability indicators are decoupled into a centralized registry in `src/config.py` and SQLite. To expand to Chennai, Mumbai, or Delhi, we simply append new station coordinates to the configuration without modifying the underlying ML pipeline."*
