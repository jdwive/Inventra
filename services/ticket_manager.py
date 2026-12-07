"""Ticket creation and management - Functional implementation."""

from typing import Dict, Any, List, Optional

from database.db_manager import query, execute
from database.models import ORMManager, Ticket
from config.logger import get_logger

logger = get_logger(__name__)


# Core ticket operations (functional)

def create_reorder_ticket(
    sku: str,
    reason: str,
    recommended_qty: int,
    vendor_id: str,
    priority: str = "medium"
) -> Dict[str, Any]:
    """Create a reorder ticket.  [ORM example 1: INSERT]

    Raw-SQL version this replaced:
        execute("INSERT INTO tickets (sku, reason, ...) VALUES (?, ?, ...)", params)
        ticket = query("SELECT * FROM tickets WHERE sku = ? AND status = 'pending'
                        ORDER BY id DESC LIMIT 1", (sku,))[0]
    That second SELECT guesses which row we just inserted - two concurrent
    inserts for the same SKU can return the wrong ticket. ORMManager.add()
    flushes and hands back the object with its real autoincrement id.

    Args:
        sku: Product SKU
        reason: Reason for reorder
        recommended_qty: Recommended quantity to order
        vendor_id: Vendor ID
        priority: Priority level (low/medium/high)

    Returns:
        Dictionary with creation result
    """
    try:
        ticket = ORMManager.add(Ticket(
            sku=sku, reason=reason, recommended_qty=recommended_qty,
            vendor_id=vendor_id, priority=priority, status="pending",
        ))
        logger.info(f"Created reorder ticket for SKU {sku}: {recommended_qty} units from {vendor_id}")
        return {
            'success': True,
            'ticket_id': ticket.id,
            'ticket': ticket.to_dict(),
            'message': f"Ticket #{ticket.id} created for {sku}"
        }

    except Exception as e:
        logger.error(f"Failed to create ticket for SKU {sku}: {e}")
        return {
            'success': False,
            'error': str(e)
        }


def get_pending_tickets(limit: int = 50) -> List[Dict[str, Any]]:
    """Get all pending tickets.

    Args:
        limit: Maximum number of tickets to return

    Returns:
        List of pending tickets
    """
    sql = """
        SELECT t.*, i.name as product_name, v.name as vendor_name
        FROM tickets t
        LEFT JOIN inventory i ON t.sku = i.sku
        LEFT JOIN vendors v ON t.vendor_id = v.vendor_id
        WHERE t.status = 'pending'
        ORDER BY CASE t.priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, t.created_at DESC
        LIMIT ?
    """
    return query(sql, (limit,))


def get_ticket_by_id(ticket_id: int) -> Optional[Dict[str, Any]]:
    """Get specific ticket by ID.

    Args:
        ticket_id: Ticket ID

    Returns:
        Ticket details or None
    """
    sql = """
        SELECT t.*, i.name as product_name, v.name as vendor_name
        FROM tickets t
        LEFT JOIN inventory i ON t.sku = i.sku
        LEFT JOIN vendors v ON t.vendor_id = v.vendor_id
        WHERE t.id = ?
    """
    tickets = query(sql, (ticket_id,))
    return tickets[0] if tickets else None


def update_ticket_status(
    ticket_id: int,
    status: str
) -> Dict[str, Any]:
    """Update ticket status.  [ORM example 2: UPDATE + validation]

    Raw-SQL version this replaced:
        rows = execute("UPDATE tickets SET status = ? WHERE id = ?", (status, ticket_id))
    That accepts any string ('shiped', 'done', ...). Here the Ticket model's
    @validates rule rejects unknown statuses before anything reaches the DB.

    Args:
        ticket_id: Ticket ID
        status: New status (pending/approved/rejected/completed)

    Returns:
        Dictionary with update result
    """
    try:
        ticket = ORMManager.update(Ticket, ticket_id, status=status)

        if ticket is None:
            return {
                'success': False,
                'error': f"Ticket #{ticket_id} not found"
            }

        logger.info(f"Updated ticket #{ticket_id} to status: {status}")
        return {
            'success': True,
            'ticket_id': ticket_id,
            'status': ticket.status,
            'message': f"Ticket #{ticket_id} updated to {status}"
        }

    except Exception as e:
        logger.error(f"Failed to update ticket #{ticket_id}: {e}")
        return {
            'success': False,
            'error': str(e)
        }


def get_ticket_stats() -> Dict[str, Any]:
    """Get ticket statistics.

    Returns:
        Dictionary with ticket counts by status and priority
    """
    # Count by status
    status_sql = """
        SELECT status, COUNT(*) as count
        FROM tickets
        GROUP BY status
    """
    status_counts = {row['status']: row['count'] for row in query(status_sql)}

    # Count by priority (pending only)
    priority_sql = """
        SELECT priority, COUNT(*) as count
        FROM tickets
        WHERE status = 'pending'
        GROUP BY priority
    """
    priority_counts = {row['priority']: row['count'] for row in query(priority_sql)}

    # Total value of pending tickets
    value_sql = """
        SELECT SUM(t.recommended_qty * v.unit_price) as total_value
        FROM tickets t
        JOIN vendors v ON t.vendor_id = v.vendor_id
        WHERE t.status = 'pending'
    """
    value_result = query(value_sql)
    total_value = value_result[0]['total_value'] if value_result and value_result[0]['total_value'] else 0

    return {
        'by_status': status_counts,
        'by_priority': priority_counts,
        'total_pending': status_counts.get('pending', 0),
        'total_value': float(total_value)
    }


# Pure calculation functions

def calculate_recommended_quantity(
    current_qty: int,
    threshold: int,
    multiplier: float = 2.0
) -> int:
    """Calculate recommended reorder quantity.

    Pure function for quantity calculation.

    Args:
        current_qty: Current quantity in stock
        threshold: Reorder threshold
        multiplier: Safety stock multiplier

    Returns:
        Recommended quantity to order
    """
    target_qty = int(threshold * multiplier)
    return max(0, target_qty - current_qty)


# Bulk ticket operations

def create_tickets_from_analysis(analysis_result: Dict[str, Any]) -> Dict[str, Any]:
    """Create tickets from Decision Agent recommendations.

    Each ticket's reason carries the risk rationale, forecast weather,
    recommended qty and financial justification. SKUs that already have a
    pending ticket are skipped (idempotent).

    Args:
        analysis_result: Analysis result from decision agent

    Returns:
        Summary of tickets created
    """
    from tools.weather import get_weather_forecast, Region  # lazy: keep services import-light

    tickets_created, skipped, errors = [], [], []
    context = analysis_result.get('context', {})
    low_stock_items = context.get('inventory', {}).get('low_stock_items', [])
    top_vendors = context.get('top_vendors', [])
    pending_skus = {t['sku'] for t in get_tickets_by_status('pending', limit=1000)}

    for item in low_stock_items:
        if item['sku'] in pending_skus:
            skipped.append({'sku': item['sku'], 'reason': 'pending ticket already exists'})
            continue

        vendor_id = item.get('vendor_id') or (top_vendors[0]['vendor_id'] if top_vendors else 'Unknown')
        vendor = query("SELECT unit_price FROM vendors WHERE vendor_id = ?", (vendor_id,))
        unit_price = vendor[0]['unit_price'] if vendor else 0.0

        qty = calculate_recommended_quantity(item['qty'], item['reorder_threshold'])
        days = get_weather_forecast(Region.parse(item.get('region')), 5)['forecast']
        worst = next((d for d in days if d['risk'] == 'high'), None) or next((d for d in days if d['risk'] == 'medium'), None)
        weather_note = f"{worst['anomaly']} on {worst['date']}" if worst else "no weather risk"
        priority = "high" if (worst and worst['risk'] == 'high') or item['qty'] <= item['reorder_threshold'] / 2 else "medium"

        reason = (
            f"Low stock: {item['qty']} units vs threshold {item['reorder_threshold']} "
            f"({item.get('region', '?')}). Weather: {weather_note}. "
            f"Forecast demand: restore to {item['reorder_threshold'] * 2} units. "
            f"Financial impact: Rs {qty * unit_price:,.0f} ({qty} x Rs {unit_price:,.0f})."
        )
        result = create_reorder_ticket(item['sku'], reason, qty, vendor_id, priority)

        if result['success']:
            tickets_created.append(result['ticket'])
        else:
            errors.append({'sku': item['sku'], 'error': result['error']})

    return {
        'tickets_created': len(tickets_created),
        'tickets': tickets_created,
        'skipped': skipped,
        'errors': errors,
        'summary': f"Created {len(tickets_created)} tickets, skipped {len(skipped)}, {len(errors)} errors"
    }


def create_bulk_tickets(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create multiple tickets at once.

    Args:
        items: List of ticket specifications

    Returns:
        Summary of bulk creation
    """
    tickets_created = []
    errors = []

    for item_spec in items:
        result = create_reorder_ticket(
            sku=item_spec['sku'],
            reason=item_spec.get('reason', 'Bulk reorder'),
            recommended_qty=item_spec['qty'],
            vendor_id=item_spec['vendor_id'],
            priority=item_spec.get('priority', 'medium')
        )

        if result['success']:
            tickets_created.append(result['ticket'])
        else:
            errors.append({'sku': item_spec['sku'], 'error': result['error']})

    return {
        'tickets_created': len(tickets_created),
        'tickets': tickets_created,
        'errors': errors
    }


# Query functions

def get_tickets_by_status(status: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Get tickets filtered by status.

    Args:
        status: Status filter
        limit: Maximum results

    Returns:
        List of tickets
    """
    sql = """
        SELECT t.*, i.name as product_name, v.name as vendor_name
        FROM tickets t
        LEFT JOIN inventory i ON t.sku = i.sku
        LEFT JOIN vendors v ON t.vendor_id = v.vendor_id
        WHERE t.status = ?
        ORDER BY t.created_at DESC
        LIMIT ?
    """
    return query(sql, (status, limit))


def get_tickets_by_priority(priority: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Get pending tickets filtered by priority.

    Args:
        priority: Priority filter (low/medium/high)
        limit: Maximum results

    Returns:
        List of tickets
    """
    sql = """
        SELECT t.*, i.name as product_name, v.name as vendor_name
        FROM tickets t
        LEFT JOIN inventory i ON t.sku = i.sku
        LEFT JOIN vendors v ON t.vendor_id = v.vendor_id
        WHERE t.status = 'pending' AND t.priority = ?
        ORDER BY t.created_at DESC
        LIMIT ?
    """
    return query(sql, (priority, limit))


# No OOP wrapper needed - use the functional API directly!
