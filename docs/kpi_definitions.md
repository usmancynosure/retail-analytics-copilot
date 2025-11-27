# KPI Definitions


## Average Order Value (AOV)
- AOV = SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)


## Gross Margin
- GM = SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount))
- If cost is missing, approximate with category-level average or document an approach. For this assignment we assume CostOfGoods ≈ 0.7 * UnitPrice if no cost present.