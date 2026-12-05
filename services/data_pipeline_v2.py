"""Data ingestion and analysis pipeline - aggregation pushed into SQL.

Drop-in replacement for services/data_pipeline.py: same public functions,
same return shapes. Differences:
  * Aggregation happens in SQLite (GROUP BY / SUM / LIMIT), so memory is
    O(groups) instead of O(rows) and no row is materialised in Python/pandas.
  * The "no recent data -> fall back to all-time" check is a single
    EXISTS probe, instead of fetching an empty frame and then the full table.
  * The inventory join only runs where name/category are actually needed,
    and for trending products it joins *after* aggregation (<= 20 rows).
  * Values are plain Python types (JSON-safe), not numpy scalars.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from database.db_manager import query

Where = Tuple[str, Tuple[Any, ...]]


def calculate_cutoff_date(days: int) -> str:
    """Return the YYYY-MM-DD date `days` ago."""
    return (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')


def _sales_window(days: Optional[int], sku: Optional[str] = None) -> Where:
    """WHERE clause for sales `s` in the last `days`, falling back to all-time.

    Internal seam shared by every date-windowed function.
    """
    conds, params = [], []
    if sku:
        conds.append("s.sku = ?")
        params.append(sku)
    if days is not None:
        cutoff = calculate_cutoff_date(days)
        date_conds = conds + ["s.date >= ?"]
        date_params = params + [cutoff]
        # ponytail: full scan when no recent rows; add INDEX sales(date) for O(log n)
        probe = f"SELECT EXISTS(SELECT 1 FROM sales s WHERE {' AND '.join(date_conds)}) AS hit"
        if query(probe, tuple(date_params))[0]['hit']:
            conds, params = date_conds, date_params
    return (" WHERE " + " AND ".join(conds)) if conds else "", tuple(params)


def _and(where: str, cond: str) -> str:
    return f"{where} AND {cond}" if where else f" WHERE {cond}"


def _float(v: Any) -> float:
    return float('nan') if v is None else float(v)


# Main analysis functions

def get_sales_patterns(sku: Optional[str] = None, days: int = 365) -> Dict[str, Any]:
    """Sales totals, top 5 sale rows, and qty/revenue by weather and region."""
    where, params = _sales_window(days, sku)

    totals = query(
        f"SELECT COUNT(*) AS n, SUM(s.qty) AS qty, SUM(s.revenue) AS revenue FROM sales s{where}",
        params,
    )[0]
    if not totals['n']:
        return {'error': 'No sales data found'}

    top_days = query(
        f"SELECT s.date, s.sku, s.qty FROM sales s{where} ORDER BY s.qty DESC, s.id LIMIT 5",
        params,
    )
    weather = query(
        f"SELECT s.weather_condition AS k, SUM(s.qty) AS v FROM sales s"
        f"{_and(where, 's.weather_condition IS NOT NULL')} GROUP BY k ORDER BY k",
        params,
    )
    regions = query(
        f"SELECT s.region AS k, SUM(s.revenue) AS v FROM sales s"
        f"{_and(where, 's.region IS NOT NULL')} GROUP BY k ORDER BY k",
        params,
    )

    total_sales = int(totals['qty'] or 0)
    return {
        'total_sales': total_sales,
        'total_revenue': _float(totals['revenue'] or 0),
        'avg_daily_sales': float(total_sales / max(days, 1)),
        'top_selling_days': top_days,
        'weather_impact': {r['k']: r['v'] for r in weather},
        'region_performance': {r['k']: r['v'] for r in regions},
        'period': f'last {days} days',
    }


def get_vendor_performance(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Vendors ranked by quality, reliability, then shortest lead time."""
    sql = """
        SELECT vendor_id, name, quality_score,
               reliability_rating AS reliability, lead_time_days
        FROM vendors
        ORDER BY quality_score DESC, reliability_rating DESC, lead_time_days ASC
    """
    if limit is not None:
        return query(sql + " LIMIT ?", (limit,))
    return query(sql)


def analyze_weather_impact(category: Optional[str] = None) -> Dict[str, Any]:
    """All-time qty / avg temperature / avg rainfall per weather condition."""
    if category:
        frm = " FROM sales s JOIN inventory i ON s.sku = i.sku"
        where, params = " WHERE i.category = ?", (category,)
    else:
        frm, where, params = " FROM sales s", "", ()

    stats = query(
        f"SELECT COUNT(*) AS n, MIN(s.temperature) AS tmin, MAX(s.temperature) AS tmax,"
        f" AVG(s.temperature) AS tavg{frm}{where}",
        params,
    )[0]
    if not stats['n']:
        return {'error': 'No data found'}

    weather_analysis = query(
        f"SELECT s.weather_condition, SUM(s.qty) AS qty, AVG(s.temperature) AS temperature,"
        f" AVG(s.rainfall) AS rainfall{frm}{_and(where, 's.weather_condition IS NOT NULL')}"
        f" GROUP BY s.weather_condition ORDER BY s.weather_condition",
        params,
    )
    best = max(weather_analysis, key=lambda r: r['qty'] or 0) if weather_analysis else None

    return {
        'category': category or 'All',
        'best_selling_condition': {
            'condition': best['weather_condition'] if best else None,
            'total_qty': int(best['qty'] or 0) if best else 0,
        },
        'avg_temp_range': {
            'min': _float(stats['tmin']),
            'max': _float(stats['tmax']),
            'avg': _float(stats['tavg']),
        },
        'weather_analysis': weather_analysis,
    }


def get_context_for_decision(region: Optional[str] = None) -> Dict[str, Any]:
    """Get comprehensive data context for decision making."""
    from agents.report_agent import get_inventory_status  # lazy: report_agent imports this module
    from tools.finance import get_financial_summary
    return {
        'inventory': get_inventory_status(region),
        'sales_patterns': get_sales_patterns(days=30),
        'financial_summary': get_financial_summary(region, days=30),
        'top_vendors': get_vendor_performance(limit=5),
        'timestamp': datetime.now().isoformat(),
    }


# Advanced analytics functions

def calculate_sales_velocity(sku: str, days: int = 30) -> float:
    """Average daily units sold for `sku` over `days` (0.0 if no sales)."""
    where, params = _sales_window(days, sku)
    row = query(f"SELECT SUM(s.qty) AS qty FROM sales s{where}", params)[0]
    return float((row['qty'] or 0) / max(days, 1))


def identify_trending_products(days: int = 30, min_sales: int = 10) -> List[Dict[str, Any]]:
    """Top 20 SKUs by units sold with at least `min_sales` units."""
    where, params = _sales_window(days)
    return query(
        f"""
        SELECT a.sku, a.qty, a.revenue, i.name, i.category
        FROM (
            SELECT s.sku, SUM(s.qty) AS qty, SUM(s.revenue) AS revenue
            FROM sales s{_and(where, 's.sku IS NOT NULL')}
            GROUP BY s.sku
            HAVING SUM(s.qty) >= ?
            ORDER BY qty DESC, s.sku
            LIMIT 20
        ) a
        LEFT JOIN inventory i ON a.sku = i.sku
        ORDER BY a.qty DESC, a.sku
        """,
        params + (min_sales,),
    )


def analyze_regional_performance(days: int = 90) -> Dict[str, Any]:
    """Qty, revenue, transaction count and average size per region."""
    where, params = _sales_window(days)
    regions = query(
        f"""
        SELECT s.region, SUM(s.qty) AS total_qty, SUM(s.revenue) AS total_revenue,
               COUNT(s.sku) AS transaction_count,
               SUM(s.revenue) * 1.0 / NULLIF(COUNT(s.sku), 0) AS avg_transaction_size
        FROM sales s{_and(where, 's.region IS NOT NULL')}
        GROUP BY s.region ORDER BY s.region
        """,
        params,
    )
    if not regions:
        return {'error': 'No sales data found'}

    return {
        'period': f'last {days} days',
        'regions': regions,
        'best_region': max(regions, key=lambda r: r['total_revenue'] or 0)['region'],
        'total_revenue': float(sum(r['total_revenue'] or 0 for r in regions)),
    }


if __name__ == "__main__":
    # Equivalence check against the original pandas implementation.
    # Run from repo root: python -m services.data_pipeline_v2
    import math, numbers
    from services import data_pipeline as old

    def same(a: Any, b: Any) -> bool:
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, numbers.Number) and isinstance(b, numbers.Number):
            return math.isclose(a, b, rel_tol=1e-9) or (math.isnan(a) and math.isnan(b))
        return a == b

    sku = query("SELECT sku FROM sales LIMIT 1")[0]['sku']
    cat = query("SELECT category FROM inventory LIMIT 1")[0]['category']
    checks = {
        'patterns': (get_sales_patterns(), old.get_sales_patterns()),
        'patterns_sku': (get_sales_patterns(sku, 30), old.get_sales_patterns(sku, 30)),
        'vendors': (get_vendor_performance(), old.get_vendor_performance()),
        'weather': (analyze_weather_impact(), old.analyze_weather_impact()),
        'weather_cat': (analyze_weather_impact(cat), old.analyze_weather_impact(cat)),
        'velocity': (calculate_sales_velocity(sku), old.calculate_sales_velocity(sku)),
        # original uses pandas' unstable sort, so tie order is arbitrary: compare tie-insensitively
        'trending': tuple(sorted(r, key=lambda x: (-x['qty'], x['sku']))
                          for r in (identify_trending_products(), old.identify_trending_products())),
        'regional': (analyze_regional_performance(), old.analyze_regional_performance()),
    }
    for name, (new, ref) in checks.items():
        assert same(new, ref), f"{name} mismatch:\nnew={new}\nold={ref}"
    print("all", len(checks), "checks match")
