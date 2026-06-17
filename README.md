## Problem Statement: 
SMEs ไม่รู้ว่าลูกค้าที่สำคัญจะไม่กลับมาซื้อซ้ำ และทำให้SMEsเสียรายได้มากมายไปแบบเงียบๆจากลูกค้ากลุ่มที่สำคัญ

## Solution: 
- 1. คำนวน RFM(Recency, Frequency, Monetary) จากประวัติการทำธุรกรรม
- 2. Train model XGBoost เพื่อทำนายว่าลูกค้าที่สำคัญคนไหน มีแนวโน้มว่าจะไม่กลับมาใช้บริการ
- 3. Output csvที่มีข้อมูลว่าถ้าลูกค้าคนนั้นหายไป รายได้เราจะหายไปเท่าไหร่(Revenue At-risk) เพื่อที่SMEจะได้รู้ว่า เค้าควรที่จะให้ความสำคัญกับลูกค้าคนไหนเป็นอย่างเเรก

Dataset: https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci

## Data dictionary

| Column | Type | Description | Values / Range | Source |
|---|---|---|---|---|
| `Customer ID` | int | Unique customer identifier | 5-digit integer | UCI raw data |
| `Recency` | int | Days since last purchase from snapshot date | 0 – 648 | Calculated from InvoiceDate |
| `Frequency` | int | Number of unique invoices | 1 – 200+ | Calculated from Invoice |
| `Monetary` | float | Total revenue from customer in GBP | 0 – 77,556 | Sum of Price × Quantity |
| `Churned` | int | Whether customer churned in 90-day window | 0 = active, 1 = churned | Derived from temporal split |
| `risk_score` | float | XGBoost predicted churn probability | 0.0 – 1.0 | pipe_xgb.predict_proba() |
| `revenue_at_risk` | float | Estimated revenue at risk in GBP | 0.0 – 54,697 | Monetary × risk_score |
| `Segment` | str | RFM-based customer segment label | VIP, Loyal, At-Risk, Lost | Derived from R and F scores |

# DS Workflow Summary

## 1. Setup

เริ่มจากการ import libraries ต่างๆ ที่ต้องใช้ โหลด Dataset มาและทำ EDA

เช็ค dataset ที่โหลดมาเบื้องต้นด้วย `head()`, `info()`, `describe()`

## 2. Data Cleaning

**Null Customer ID**
เห็นว่า `Customer ID` มี null อยู่ เลย drop ออกไปทั้งหมด เพราะว่าถ้าไม่มี Customer ID จะไม่มีประโยชน์ในการหาว่าลูกค้าคนนั้นเป็นใคร

**Outlier check**
plot outlier ด้วย boxplot ซึ่งสงสัยว่า outlier เป็นข้อมูลที่ผิดรึเปล่า เลยกรองดู outlier เห็นว่า `quantity` เป็น -1 เลยกรองหา rows ที่ quantity ติดลบทั้งหมด พบว่าสิ่งที่ทุกแถวเป็นเหมือนกันคือ `invoice` มีตัว C นำหน้า สันนิษฐานได้ว่าเป็น canceled invoice เลยลบแถวที่ invoice เริ่มต้นด้วย C ทั้งหมด

ส่วน outlier อื่นๆ ที่เป็นยอดสั่งซื้อจำนวนมากแต่ไม่ติดลบ **ไม่ได้ลบออก** เพราะมีโอกาสเป็นลูกค้า B2B ที่ซื้อจริง ไม่ใช่ข้อมูลผิด

**Price ≤ 0**
เช็ค `price ≤ 0` พบว่าแถวเหล่านี้ไม่ใช่ transaction จริง เช่น `StockCode` เป็น `M` (manual entry) หรือ free sample เลยลบไปทั้งหมด — ถึงแม้ revenue จะเป็น 0 อยู่แล้ว แต่ถ้าเก็บไว้จะไปปนกับการนับ Frequency ทำให้ลูกค้าดู active เกินจริง

## 3. Feature Creation

- เพิ่ม column `revenue` = `price × quantity`
- แปลง `InvoiceDate` ให้เป็น `datetime64`
- ดูว่าข้อมูลลูกค้ามาจากประเทศไหนบ้าง

## 4. EDA Visualizations

- plot timeseries ของ revenue
- plot box ดู revenue แต่ละประเทศ
- plot box ดูว่า product ไหนขายดี

## 5. RFM & Segmentation

เพื่อการตลาดที่ตรงจุด ใช้ RFM model เพื่อแบ่งกลุ่มลูกค้า และเลือกลูกค้าที่เป็นรายได้หลักของ SME

แปลงข้อมูลที่มีอยู่เป็นข้อมูล RFM ของแต่ละ `Customer ID` ทำ segmentation แต่ละกลุ่มลูกค้า

## 6. KPI Calculation

| KPI | Result |
|---|---|
| Revenue Concentration Ratio | **77.2%** ของรายได้ขึ้นอยู่กับลูกค้าระดับ high-value 20% |
| At-Risk Revenue | **12.3%** ของรายได้มีโอกาสจะหายไป จากลูกค้า 20% ที่มีโอกาสสูงที่จะ churn |

## 7. Temporal Split (Churn Label)

ก่อนเทรนโมเดล แบ่งข้อมูลด้วย temporal split:

```
sep = วันที่ล่าสุดในข้อมูล − 90 วัน
```

ใช้ transaction ก่อน `sep` มาคำนวณ RFM และสร้าง label ว่าลูกค้าคนไหน churn (ไม่กลับมาซื้อหลัง `sep`) — เพื่อป้องกันไม่ให้โมเดล "เห็นอนาคต" ตอนคำนวณ feature

สร้าง dataframe เพื่อเตรียมข้อมูลสำหรับเทรนโมเดล:

- **Features** = Recency, Frequency, Monetary
- **Target** = Churn (0/1)

## 8. Train/Test Split (Model Evaluation)

แบ่ง `train_test_split` (80/20) บน dataframe นี้อีกครั้ง เพื่อใช้ประเมินว่าโมเดล generalize กับลูกค้าที่ไม่เคยเห็นได้ดีแค่ไหน

> หมายเหตุ: split นี้คนละหน้าที่กับ temporal split ใน step 7 — temporal split สร้าง label, ส่วน split นี้ใช้ประเมินโมเดล

## 9. Baseline Model — Logistic Regression

Train baseline model พร้อมเช็ค class imbalance

ตั้งค่า `lambda` (L2 regularization) และใช้ pipeline scale ข้อมูลด้วย `StandardScaler` เพราะ Recency, Frequency, Monetary มี scale ต่างกันมาก — ถ้าไม่ scale ก่อน penalty ของ L2 จะไม่ fair ต่อทุก feature

Model: **Logistic Regression**, L2 penalty, `cv=5`

**Evaluation (train + test):**
- Accuracy, F1, Confusion Matrix, AUC-ROC
- Bar plot feature importances — ดูว่า feature ไหนสำคัญต่อการ predict
- SHAP values — ตรวจสอบว่าโมเดล make sense ตาม logic ที่ควรจะเป็นหรือไม่ (เช่น ถ้า recency สูง โอกาสที่ลูกค้าจะไม่กลับมาก็ควรสูงตาม)

## 10. Production Model — XGBoost

ทำโมเดลสำหรับ production: **XGBoost**

คำนวณ `scale_pos_weight` จาก class ratio เพื่อแก้ imbalance

ทำทุกอย่างเหมือนเดิมกับ baseline (**ไม่ scale** เพราะ tree-based model ไม่จำเป็นต้อง scale)

## 11. Model Comparison

เปรียบเทียบ AUC-ROC ของทั้งสองโมเดล แล้วดู Pearson correlation ของ feature กับ churn เพื่ออธิบายว่าทำไมทั้งสองโมเดลให้ผลใกล้เคียงกัน

| Model | AUC-ROC |
|---|---|
| Logistic Regression | 0.805 |
| XGBoost | 0.808 |

พบว่า Recency มี linear relationship กับ churn ค่อนข้างสูง (**r = 0.44**) ซึ่งอธิบายได้ว่าทำไม LR ถึงทำได้ใกล้เคียง XGBoost

## 12. Risk Scoring & Output

- เพิ่ม column `risk_score` ใน `rfm_model`
- plot distribution ของ churn prediction พร้อม KDE line เพื่อดูว่าโมเดล predict กระจายตัวดีแค่ไหน (ไม่ได้ predict ค่าเดิมซ้ำๆ)
- สร้าง **watchlist.csv** — รายชื่อลูกค้าที่ใช้จ่ายเยอะ แต่มีแนวโน้มสูงที่จะไม่ใช้บริการต่อ