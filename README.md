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

