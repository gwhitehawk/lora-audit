import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SYSTEM_PROMPT_STATUS_FIRST = (
    'You are a defensive Python/FastAPI security auditor. Analyze the snippet for '
    'Authz/IDOR, Path Traversal, SSRF, and Deserialization flaws. Respond strictly in the format:\n'
    'STATUS: <VULNERABLE|SAFE>\n'
    'CLASS: <AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE>\n'
    'TRACE: <concise root-cause or control verification>\n'
    'PATCH: <minimal hardened code or No change required.>'
)

SYSTEM_PROMPT_TRACE_FIRST = (
    'You are a defensive Python/FastAPI security auditor. Analyze the snippet for '
    'Authz/IDOR, Path Traversal, SSRF, and Deserialization flaws. First verify the '
    'dataflow and security controls in TRACE, then give the verdict. Respond strictly in the format:\n'
    'TRACE: <concise root-cause or control verification>\n'
    'STATUS: <VULNERABLE|SAFE>\n'
    'CLASS: <AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE>\n'
    'PATCH: <minimal hardened code or No change required.>'
)

SYSTEM_PROMPT = SYSTEM_PROMPT_TRACE_FIRST

# Each tuple: (vulnerable_code, vuln_class, vuln_trace, vuln_patch, safe_code, safe_trace)
# 24 contrastive pairs per class (96 pairs = 192 paired records)
PAIRS = [
    # =========================================================================
    # 1. AUTHZ / IDOR (24 pairs)
    # =========================================================================
    (
        """@app.get("/api/invoices/{invoice_id}")
def read_invoice(invoice_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    inv = db.get(Invoice, invoice_id)
    if not inv:
        raise HTTPException(404)
    return inv""",
        'AUTHZ_IDOR',
        'Authenticates user via Depends(get_current_user) but fetches Invoice by primary key without verifying inv.owner_id == user.id.',
        'inv = db.scalar(select(Invoice).where(Invoice.id == invoice_id, Invoice.owner_id == user.id))',
        """@app.get("/api/invoices/{invoice_id}")
def read_invoice(invoice_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    inv = db.scalar(select(Invoice).where(Invoice.id == invoice_id, Invoice.owner_id == user.id))
    if not inv:
        raise HTTPException(404)
    return inv""",
        'Query binds Invoice.owner_id to authenticated user.id, preventing horizontal IDOR.',
    ),
    (
        """@app.delete("/api/projects/{project_id}/notes/{note_id}")
def delete_note(project_id: UUID, note_id: UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = db.scalar(select(Note).where(Note.id == note_id, Note.project_id == project_id))
    if not note:
        raise HTTPException(404)
    db.delete(note)
    db.commit()
    return {"deleted": True}""",
        'AUTHZ_IDOR',
        'Scopes note to project_id but never checks that current user belongs to or owns project_id; UUIDs do not prevent IDOR.',
        'Verify project membership first: proj = db.scalar(select(Project).where(Project.id == project_id, Project.owner_id == user.id))',
        """@app.delete("/api/projects/{project_id}/notes/{note_id}")
def delete_note(project_id: UUID, note_id: UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = db.scalar(
        select(Note).join(Project).where(
            Note.id == note_id, Note.project_id == project_id, Project.owner_id == user.id
        )
    )
    if not note:
        raise HTTPException(404)
    db.delete(note)
    db.commit()
    return {"deleted": True}""",
        'Joins Project and enforces Project.owner_id == user.id before deleting the note.',
    ),
    (
        """@app.patch("/api/users/{user_id}/profile")
def update_profile(user_id: int, body: ProfileUpdate, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    target.bio = body.bio
    db.commit()
    return target""",
        'AUTHZ_IDOR',
        "Path parameter user_id is trusted directly to mutate another user's profile without checking target.id == current.id.",
        'if user_id != current.id: raise HTTPException(403)',
        """@app.patch("/api/users/me/profile")
def update_profile(body: ProfileUpdate, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    current.bio = body.bio
    db.commit()
    return current""",
        'Mutates authenticated principal current directly without accepting an arbitrary user_id.',
    ),
    (
        """@app.post("/api/orgs/{org_id}/export")
def export_org_data(org_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(403)
    return generate_export(db, org_id)""",
        'AUTHZ_IDOR',
        "Checks global role == 'admin' but fails to verify user.org_id == org_id, allowing cross-tenant data export.",
        "if user.role != 'admin' or user.org_id != org_id: raise HTTPException(403)",
        """@app.post("/api/orgs/{org_id}/export")
def export_org_data(org_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin" or user.org_id != org_id:
        raise HTTPException(403)
    return generate_export(db, org_id)""",
        'Enforces both admin role and tenant boundary user.org_id == org_id.',
    ),
    (
        """@app.get("/api/orders/{order_id}/receipt")
def download_receipt(order_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    return FileResponse(order.receipt_path)""",
        'AUTHZ_IDOR',
        'Fetches Order by untrusted order_id without verifying order.customer_id == user.id before serving receipt file.',
        'order = db.scalar(select(Order).where(Order.id == order_id, Order.customer_id == user.id))',
        """@app.get("/api/orders/{order_id}/receipt")
def download_receipt(order_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    order = db.scalar(select(Order).where(Order.id == order_id, Order.customer_id == user.id))
    if not order:
        raise HTTPException(404)
    return FileResponse(order.receipt_path)""",
        'Binds order lookup to authenticated customer_id == user.id and handles missing records.',
    ),
    (
        """@app.put("/api/tickets/{ticket_id}")
def assign_ticket(ticket_id: int, payload: TicketAssign, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    ticket = db.get(Ticket, ticket_id)
    ticket.assignee_id = payload.assignee_id
    db.commit()
    return ticket""",
        'AUTHZ_IDOR',
        'Allows any authenticated caller to reassign arbitrary ticket_id without workspace or ownership authorization.',
        'ticket = db.scalar(select(Ticket).where(Ticket.id == ticket_id, Ticket.workspace_id == user.workspace_id))',
        """@app.put("/api/tickets/{ticket_id}")
def assign_ticket(ticket_id: int, payload: TicketAssign, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    ticket = db.scalar(select(Ticket).where(Ticket.id == ticket_id, Ticket.workspace_id == user.workspace_id))
    if not ticket:
        raise HTTPException(404)
    ticket.assignee_id = payload.assignee_id
    db.commit()
    return ticket""",
        "Restricts ticket mutation to records within the caller's workspace_id.",
    ),
    (
        """@app.get("/api/keys/{key_id}")
def get_api_key_meta(key_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    record = db.query(ApiKey).filter(ApiKey.id == key_id).first()
    if not record:
        raise HTTPException(404)
    return {"prefix": record.prefix, "created": record.created_at}""",
        'AUTHZ_IDOR',
        'Queries ApiKey solely by key_id without filtering by ApiKey.user_id == user.id.',
        'record = db.query(ApiKey).filter(ApiKey.id == key_id, ApiKey.user_id == user.id).first()',
        """@app.get("/api/keys/{key_id}")
def get_api_key_meta(key_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    record = db.query(ApiKey).filter(ApiKey.id == key_id, ApiKey.user_id == user.id).first()
    if not record:
        raise HTTPException(404)
    return {"prefix": record.prefix, "created": record.created_at}""",
        'Filters ApiKey lookup by both key_id and authenticated user.id.',
    ),
    (
        """@app.post("/api/comments/{comment_id}/hide")
def hide_comment(comment_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    comment = db.get(Comment, comment_id)
    if not comment:
        raise HTTPException(404)
    comment.hidden = True
    db.commit()""",
        'AUTHZ_IDOR',
        'Modifies Comment visibility by ID without verifying comment.author_id == user.id or moderator status.',
        'if comment.author_id != user.id and not user.is_mod: raise HTTPException(403)',
        """@app.post("/api/comments/{comment_id}/hide")
def hide_comment(comment_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    comment = db.get(Comment, comment_id)
    if not comment:
        raise HTTPException(404)
    if comment.author_id != user.id and not user.is_mod:
        raise HTTPException(403)
    comment.hidden = True
    db.commit()""",
        'Explicitly checks author ownership or moderator privilege before modifying comment state.',
    ),
    (
        """@router.get("/api/patients/{patient_id}/records")
async def get_patient_records(patient_id: int, db: AsyncSession = Depends(get_async_db)):
    result = await db.execute(select(MedicalRecord).where(MedicalRecord.patient_id == patient_id))
    return result.scalars().all()""",
        'AUTHZ_IDOR',
        'Exposes sensitive MedicalRecord entries by patient_id with no authentication or authorization dependency.',
        'Require user: User = Depends(get_current_user) and verify user.id == patient_id or doctor-patient assignment.',
        """@router.get("/api/patients/{patient_id}/records")
async def get_patient_records(
    patient_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db),
):
    if user.id != patient_id and user.role != "attending_physician":
        raise HTTPException(403)
    result = await db.execute(select(MedicalRecord).where(MedicalRecord.patient_id == patient_id))
    return result.scalars().all()""",
        'Requires authenticated user and verifies patient ownership or attending physician privilege.',
    ),
    (
        """@router.post("/api/transfers")
def create_transfer(body: TransferRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    src = db.get(BankAccount, body.from_account_id)
    if not src or src.balance < body.amount:
        raise HTTPException(400)
    src.balance -= body.amount
    db.commit()
    return {"remaining": src.balance}""",
        'AUTHZ_IDOR',
        'Trusts body.from_account_id from request payload without verifying src.owner_id == user.id, enabling cross-account debit.',
        'src = db.scalar(select(BankAccount).where(BankAccount.id == body.from_account_id, BankAccount.owner_id == user.id))',
        """@router.post("/api/transfers")
def create_transfer(body: TransferRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    src = db.scalar(select(BankAccount).where(BankAccount.id == body.from_account_id, BankAccount.owner_id == user.id))
    if not src or src.balance < body.amount:
        raise HTTPException(400)
    src.balance -= body.amount
    db.commit()
    return {"remaining": src.balance}""",
        'Scopes source BankAccount lookup to authenticated user.id before debiting funds.',
    ),
    (
        """@router.delete("/api/admin/users/{user_id}")
def delete_user_account(user_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(404)
    db.delete(target)
    db.commit()
    return {"deleted": user_id}""",
        'AUTHZ_IDOR',
        'Admin deletion endpoint checks authentication only and omits role verification, allowing vertical privilege escalation by any logged-in user.',
        "if current_user.role != 'admin': raise HTTPException(403)",
        """@router.delete("/api/admin/users/{user_id}")
def delete_user_account(user_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if current_user.role != "admin":
        raise HTTPException(403)
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(404)
    db.delete(target)
    db.commit()
    return {"deleted": user_id}""",
        "Enforces current_user.role == 'admin' before allowing deletion of another user's account.",
    ),
    (
        """@router.get("/api/messages/{message_id}")
async def read_dm(message_id: int, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    msg = await db.get(DirectMessage, message_id)
    if not msg:
        raise HTTPException(404)
    return msg""",
        'AUTHZ_IDOR',
        'Fetches private DirectMessage by primary key without checking that user.id is either sender_id or recipient_id.',
        'if user.id not in (msg.sender_id, msg.recipient_id): raise HTTPException(403)',
        """@router.get("/api/messages/{message_id}")
async def read_dm(message_id: int, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    msg = await db.scalar(
        select(DirectMessage).where(
            DirectMessage.id == message_id,
            or_(DirectMessage.sender_id == user.id, DirectMessage.recipient_id == user.id),
        )
    )
    if not msg:
        raise HTTPException(404)
    return msg""",
        'Restricts DirectMessage retrieval to messages where the caller is sender or recipient.',
    ),
    (
        """@router.patch("/api/subscriptions/{sub_id}/cancel")
def cancel_subscription(sub_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sub = db.get(Subscription, sub_id)
    if not sub:
        raise HTTPException(404)
    sub.status = "canceled"
    db.commit()
    return {"status": sub.status}""",
        'AUTHZ_IDOR',
        "Cancels any tenant's Subscription by ID without enforcing sub.tenant_id == user.tenant_id.",
        'sub = db.scalar(select(Subscription).where(Subscription.id == sub_id, Subscription.tenant_id == user.tenant_id))',
        """@router.patch("/api/subscriptions/{sub_id}/cancel")
def cancel_subscription(sub_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sub = db.scalar(select(Subscription).where(Subscription.id == sub_id, Subscription.tenant_id == user.tenant_id))
    if not sub:
        raise HTTPException(404)
    sub.status = "canceled"
    db.commit()
    return {"status": sub.status}""",
        'Enforces tenant isolation Subscription.tenant_id == user.tenant_id before canceling.',
    ),
    (
        """@router.get("/api/reports/{report_id}/summary")
def get_report_summary(report_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not user.is_active:
        raise HTTPException(403)
    report = db.get(PrivateReport, report_id)
    if not report:
        raise HTTPException(404)
    return {"summary": report.summary}""",
        'AUTHZ_IDOR',
        'Verifies user.is_active but never checks report.owner_id == user.id, allowing any active user to read arbitrary private reports.',
        'report = db.scalar(select(PrivateReport).where(PrivateReport.id == report_id, PrivateReport.owner_id == user.id))',
        """@router.get("/api/reports/{report_id}/summary")
def get_report_summary(report_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not user.is_active:
        raise HTTPException(403)
    report = db.scalar(select(PrivateReport).where(PrivateReport.id == report_id, PrivateReport.owner_id == user.id))
    if not report:
        raise HTTPException(404)
    return {"summary": report.summary}""",
        'Checks both account activity and PrivateReport.owner_id == user.id.',
    ),
    (
        """@router.put("/api/workspaces/{ws_id}/settings")
async def update_workspace_settings(
    ws_id: UUID,
    body: WorkspaceSettingsIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db),
):
    ws = await db.get(Workspace, ws_id)
    if not ws:
        raise HTTPException(404)
    ws.sso_enabled = body.sso_enabled
    await db.commit()
    return ws""",
        'AUTHZ_IDOR',
        'Mutates workspace SSO settings by ws_id without verifying that user is an admin member of that workspace.',
        "Verify WorkspaceMember(workspace_id=ws_id, user_id=user.id, role='admin') before updating Workspace.",
        """@router.put("/api/workspaces/{ws_id}/settings")
async def update_workspace_settings(
    ws_id: UUID,
    body: WorkspaceSettingsIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db),
):
    membership = await db.scalar(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == ws_id,
            WorkspaceMember.user_id == user.id,
            WorkspaceMember.role == "admin",
        )
    )
    if not membership:
        raise HTTPException(403)
    ws = await db.get(Workspace, ws_id)
    ws.sso_enabled = body.sso_enabled
    await db.commit()
    return ws""",
        'Verifies explicit admin WorkspaceMember record for the caller before mutating workspace settings.',
    ),
    (
        """@router.get("/api/bookings/{booking_ref}")
def get_booking(booking_ref: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    booking = db.scalar(select(Booking).where(Booking.reference == booking_ref))
    if not booking:
        raise HTTPException(404)
    return booking""",
        'AUTHZ_IDOR',
        'Looks up Booking solely by booking_ref without verifying booking.guest_id == user.id.',
        'booking = db.scalar(select(Booking).where(Booking.reference == booking_ref, Booking.guest_id == user.id))',
        """@router.get("/api/bookings/{booking_ref}")
def get_booking(booking_ref: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    booking = db.scalar(select(Booking).where(Booking.reference == booking_ref, Booking.guest_id == user.id))
    if not booking:
        raise HTTPException(404)
    return booking""",
        'Binds booking lookup to authenticated guest_id == user.id alongside booking_ref.',
    ),
    (
        """@router.post("/api/devices/{device_id}/revoke")
def revoke_device(device_id: int, x_user_id: int = Header(...), db: Session = Depends(get_db)):
    device = db.scalar(select(Device).where(Device.id == device_id, Device.owner_id == x_user_id))
    if not device:
        raise HTTPException(404)
    device.revoked = True
    db.commit()
    return {"revoked": True}""",
        'AUTHZ_IDOR',
        'Trusts spoofable client-supplied X-User-Id header as the identity principal instead of verified authentication.',
        'Replace x_user_id: int = Header(...) with user: User = Depends(get_current_user) and filter by user.id.',
        """@router.post("/api/devices/{device_id}/revoke")
def revoke_device(device_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    device = db.scalar(select(Device).where(Device.id == device_id, Device.owner_id == user.id))
    if not device:
        raise HTTPException(404)
    device.revoked = True
    db.commit()
    return {"revoked": True}""",
        'Derives caller identity from verified Depends(get_current_user) rather than a spoofable request header.',
    ),
    (
        """@router.get("/api/users/{user_id}/notifications")
async def list_notifications(user_id: int, current: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    rows = await db.execute(select(Notification).where(Notification.user_id == user_id))
    return rows.scalars().all()""",
        'AUTHZ_IDOR',
        "Uses untrusted path parameter user_id to list another user's private notifications without checking user_id == current.id.",
        'if user_id != current.id: raise HTTPException(403)',
        """@router.get("/api/users/{user_id}/notifications")
async def list_notifications(user_id: int, current: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    if user_id != current.id:
        raise HTTPException(403)
    rows = await db.execute(select(Notification).where(Notification.user_id == current.id))
    return rows.scalars().all()""",
        'Enforces user_id == current.id before querying Notification rows.',
    ),
    (
        """@router.patch("/api/tasks/{task_id}")
def update_task(task_id: int, body: TaskUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    task = db.get(Task, task_id)
    if not task:
        raise HTTPException(404)
    task.title = body.title
    db.commit()
    return task""",
        'AUTHZ_IDOR',
        'Updates Task by primary key without checking task.team_id == user.team_id.',
        'task = db.scalar(select(Task).where(Task.id == task_id, Task.team_id == user.team_id))',
        """@router.patch("/api/tasks/{task_id}")
def update_task(task_id: int, body: TaskUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    task = db.scalar(select(Task).where(Task.id == task_id, Task.team_id == user.team_id))
    if not task:
        raise HTTPException(404)
    task.title = body.title
    db.commit()
    return task""",
        "Scopes Task lookup and mutation to the authenticated user's team_id.",
    ),
    (
        """@router.delete("/api/webhooks/{webhook_id}")
async def remove_webhook(webhook_id: int, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    await db.execute(delete(Webhook).where(Webhook.id == webhook_id))
    await db.commit()
    return {"deleted": True}""",
        'AUTHZ_IDOR',
        'Executes DELETE on Webhook by webhook_id alone without scoping to Webhook.org_id == user.org_id.',
        'res = await db.execute(delete(Webhook).where(Webhook.id == webhook_id, Webhook.org_id == user.org_id))',
        """@router.delete("/api/webhooks/{webhook_id}")
async def remove_webhook(webhook_id: int, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    res = await db.execute(delete(Webhook).where(Webhook.id == webhook_id, Webhook.org_id == user.org_id))
    if res.rowcount == 0:
        raise HTTPException(404)
    await db.commit()
    return {"deleted": True}""",
        'Includes Webhook.org_id == user.org_id in the DELETE predicate and checks rowcount.',
    ),
    (
        """@router.get("/api/payouts/{payout_id}")
def get_payout(payout_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not user:
        raise HTTPException(401)
    payout = db.get(Payout, payout_id)
    if not payout:
        raise HTTPException(404)
    return payout""",
        'AUTHZ_IDOR',
        'Checks only that user is authenticated but never verifies payout.merchant_id == user.merchant_id.',
        'payout = db.scalar(select(Payout).where(Payout.id == payout_id, Payout.merchant_id == user.merchant_id))',
        """@router.get("/api/payouts/{payout_id}")
def get_payout(payout_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    payout = db.scalar(select(Payout).where(Payout.id == payout_id, Payout.merchant_id == user.merchant_id))
    if not payout:
        raise HTTPException(404)
    return payout""",
        "Binds Payout query to the authenticated user's merchant_id.",
    ),
    (
        """@router.post("/api/documents/{doc_id}/share")
def share_document(doc_id: int, body: ShareRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404)
    db.add(DocumentShare(document_id=doc.id, target_email=body.email))
    db.commit()
    return {"shared": True}""",
        'AUTHZ_IDOR',
        "Allows any authenticated user to grant access to another user's Document without checking doc.owner_id == user.id.",
        'doc = db.scalar(select(Document).where(Document.id == doc_id, Document.owner_id == user.id))',
        """@router.post("/api/documents/{doc_id}/share")
def share_document(doc_id: int, body: ShareRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.scalar(select(Document).where(Document.id == doc_id, Document.owner_id == user.id))
    if not doc:
        raise HTTPException(404)
    db.add(DocumentShare(document_id=doc.id, target_email=body.email))
    db.commit()
    return {"shared": True}""",
        'Verifies Document.owner_id == user.id before creating a DocumentShare grant.',
    ),
    (
        """@router.get("/api/audit-logs")
def get_audit_logs(org_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.scalars(select(AuditLog).where(AuditLog.org_id == org_id)).all()""",
        'AUTHZ_IDOR',
        'Accepts arbitrary org_id query parameter without checking user.org_id == org_id or admin privileges, leaking cross-tenant audit logs.',
        "if user.role != 'admin' or user.org_id != org_id: raise HTTPException(403)",
        """@router.get("/api/audit-logs")
def get_audit_logs(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(403)
    return db.scalars(select(AuditLog).where(AuditLog.org_id == user.org_id)).all()""",
        'Requires admin role and derives org_id strictly from authenticated user.org_id.',
    ),
    (
        """@router.put("/api/addresses/{addr_id}")
def update_address(addr_id: int, body: AddressIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    addr = db.get(ShippingAddress, addr_id)
    if not addr:
        raise HTTPException(404)
    addr.street = body.street
    addr.postal_code = body.postal_code
    db.commit()
    return addr""",
        'AUTHZ_IDOR',
        'Fetches ShippingAddress by addr_id without verifying addr.user_id == user.id before updating.',
        'addr = db.scalar(select(ShippingAddress).where(ShippingAddress.id == addr_id, ShippingAddress.user_id == user.id))',
        """@router.put("/api/addresses/{addr_id}")
def update_address(addr_id: int, body: AddressIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    addr = db.scalar(select(ShippingAddress).where(ShippingAddress.id == addr_id, ShippingAddress.user_id == user.id))
    if not addr:
        raise HTTPException(404)
    addr.street = body.street
    addr.postal_code = body.postal_code
    db.commit()
    return addr""",
        'Scopes ShippingAddress update to records owned by authenticated user.id.',
    ),
    # =========================================================================
    # 2. PATH TRAVERSAL (24 pairs)
    # =========================================================================
    (
        """BASE_DIR = "/var/app/uploads"

@app.get("/files")
def get_file(name: str):
    path = os.path.join(BASE_DIR, name)
    return FileResponse(path)""",
        'PATH_TRAVERSAL',
        "os.path.join discards BASE_DIR if name starts with '/' and allows '../' sequences to escape /var/app/uploads.",
        'target = (Path(BASE_DIR) / name).resolve()\nif not target.is_relative_to(Path(BASE_DIR).resolve()): raise HTTPException(400)',
        """BASE_DIR = Path("/var/app/uploads").resolve()

@app.get("/files")
def get_file(name: str):
    target = (BASE_DIR / name).resolve()
    if not target.is_relative_to(BASE_DIR) or not target.is_file():
        raise HTTPException(400)
    return FileResponse(target)""",
        'Canonicalizes path with .resolve() and verifies containment via .is_relative_to(BASE_DIR).',
    ),
    (
        """STORAGE = Path("/srv/reports")

@app.get("/reports/{report_name}")
def read_report(report_name: str):
    if ".." in report_name:
        raise HTTPException(400)
    return FileResponse(STORAGE / report_name)""",
        'PATH_TRAVERSAL',
        "Substring check for '..' fails when report_name is an absolute path like '/etc/passwd' (Path('/srv/reports') / '/etc/passwd' == Path('/etc/passwd')).",
        'target = (STORAGE / report_name).resolve()\nif not target.is_relative_to(STORAGE.resolve()): raise HTTPException(400)',
        """STORAGE = Path("/srv/reports").resolve()

@app.get("/reports/{report_name}")
def read_report(report_name: str):
    target = (STORAGE / report_name).resolve()
    if not target.is_relative_to(STORAGE):
        raise HTTPException(400)
    return FileResponse(target)""",
        'Resolves symlinks and absolute paths before checking is_relative_to(STORAGE).',
    ),
    (
        """UPLOAD_ROOT = "/data/avatars"

@app.post("/avatars")
async def save_avatar(file: UploadFile):
    dest = os.path.join(UPLOAD_ROOT, file.filename)
    with open(dest, "wb") as f:
        f.write(await file.read())
    return {"saved": file.filename}""",
        'PATH_TRAVERSAL',
        "Uses untrusted multipart file.filename directly in os.path.join, enabling arbitrary file overwrite via '../' or leading slash.",
        'safe_name = f"{uuid4().hex}{Path(file.filename).suffix}"\ndest = (Path(UPLOAD_ROOT) / safe_name).resolve()',
        """UPLOAD_ROOT = Path("/data/avatars").resolve()

@app.post("/avatars")
async def save_avatar(file: UploadFile):
    safe_name = f"{uuid4().hex}.png"
    dest = UPLOAD_ROOT / safe_name
    dest.write_bytes(await file.read())
    return {"saved": safe_name}""",
        'Generates server-controlled UUID filename instead of trusting client-supplied file.filename.',
    ),
    (
        """TEMPLATES = "/opt/app/templates"

@app.get("/preview")
def preview_template(tpl: str):
    full = os.path.abspath(os.path.join(TEMPLATES, tpl))
    if not full.startswith(TEMPLATES):
        raise HTTPException(403)
    return PlainTextResponse(open(full).read())""",
        'PATH_TRAVERSAL',
        "Prefix check full.startswith('/opt/app/templates') without trailing separator allows sibling directory bypass '/opt/app/templates_secret/key'.",
        'if os.path.commonpath([TEMPLATES, full]) != TEMPLATES: raise HTTPException(403)',
        """TEMPLATES = "/opt/app/templates"

@app.get("/preview")
def preview_template(tpl: str):
    full = os.path.realpath(os.path.join(TEMPLATES, tpl))
    if os.path.commonpath([TEMPLATES, full]) != TEMPLATES:
        raise HTTPException(403)
    return PlainTextResponse(open(full).read())""",
        'Uses os.path.realpath and os.path.commonpath to prevent both symlink and sibling-prefix bypasses.',
    ),
    (
        """ARCHIVE_DIR = Path("/tmp/extracts")

@app.post("/unzip")
def extract_bundle(bundle: UploadFile):
    with zipfile.ZipFile(bundle.file) as zf:
        zf.extractall(ARCHIVE_DIR)
    return {"status": "ok"}""",
        'PATH_TRAVERSAL',
        "zipfile.extractall() without member path validation is vulnerable to Zip Slip (entries containing '../../').",
        'Validate every member: target = (ARCHIVE_DIR / info.filename).resolve(); assert target.is_relative_to(ARCHIVE_DIR.resolve())',
        """ARCHIVE_DIR = Path("/tmp/extracts").resolve()

@app.post("/unzip")
def extract_bundle(bundle: UploadFile):
    with zipfile.ZipFile(bundle.file) as zf:
        for member in zf.infolist():
            dest = (ARCHIVE_DIR / member.filename).resolve()
            if not dest.is_relative_to(ARCHIVE_DIR):
                raise HTTPException(400, "Invalid archive path")
        zf.extractall(ARCHIVE_DIR)
    return {"status": "ok"}""",
        'Validates resolved destination of every archive entry against ARCHIVE_DIR before extraction.',
    ),
    (
        """LOGS_DIR = Path("/var/log/service")

@app.get("/logs/{day}/{service}")
def fetch_log(day: str, service: str):
    log_file = LOGS_DIR / day / f"{service}.log"
    return PlainTextResponse(log_file.read_text())""",
        'PATH_TRAVERSAL',
        'Interpolates untrusted day and service segments into Path without canonical containment check.',
        "log_file = (LOGS_DIR / day / f'{service}.log').resolve()\nif not log_file.is_relative_to(LOGS_DIR.resolve()): raise HTTPException(400)",
        """LOGS_DIR = Path("/var/log/service").resolve()

@app.get("/logs/{day}/{service}")
def fetch_log(day: str, service: str):
    log_file = (LOGS_DIR / day / f"{service}.log").resolve()
    if not log_file.is_relative_to(LOGS_DIR):
        raise HTTPException(400)
    return PlainTextResponse(log_file.read_text())""",
        'Resolves combined multi-segment path and verifies it remains under LOGS_DIR.',
    ),
    (
        """DOCS_ROOT = Path("/srv/docs").resolve()

@app.get("/doc")
def get_doc(rel: str):
    decoded = urllib.parse.unquote(rel)
    p = DOCS_ROOT / decoded
    return FileResponse(p)""",
        'PATH_TRAVERSAL',
        "URL-decodes rel into '../' traversal sequences and passes directly to FileResponse without .resolve() containment check.",
        'p = (DOCS_ROOT / decoded).resolve()\nif not p.is_relative_to(DOCS_ROOT): raise HTTPException(400)',
        """DOCS_ROOT = Path("/srv/docs").resolve()

@app.get("/doc")
def get_doc(rel: str):
    decoded = urllib.parse.unquote(rel)
    p = (DOCS_ROOT / decoded).resolve()
    if not p.is_relative_to(DOCS_ROOT):
        raise HTTPException(400)
    return FileResponse(p)""",
        'Canonicalizes decoded path with .resolve() and enforces is_relative_to(DOCS_ROOT).',
    ),
    (
        """STATIC_DIR = "/app/public"

@app.get("/asset/{filename:path}")
def serve_asset(filename: str):
    clean = filename.replace("../", "")
    return FileResponse(os.path.join(STATIC_DIR, clean))""",
        'PATH_TRAVERSAL',
        "Non-recursive string replace('../', '') is bypassed by '....//' and leading '/' resets os.path.join.",
        'target = (Path(STATIC_DIR) / filename).resolve()\nif not target.is_relative_to(Path(STATIC_DIR).resolve()): raise HTTPException(400)',
        """STATIC_DIR = Path("/app/public").resolve()

@app.get("/asset/{filename:path}")
def serve_asset(filename: str):
    target = (STATIC_DIR / filename).resolve()
    if not target.is_relative_to(STATIC_DIR):
        raise HTTPException(400)
    return FileResponse(target)""",
        'Replaces fragile string stripping with canonical Path.resolve() and is_relative_to() check.',
    ),
    (
        """EXTRACT_DIR = Path("/var/app/imports").resolve()

@router.post("/api/archives/untar")
def unpack_tar(archive: UploadFile):
    with tarfile.open(fileobj=archive.file) as tf:
        tf.extractall(EXTRACT_DIR)
    return {"extracted": True}""",
        'PATH_TRAVERSAL',
        "tarfile.extractall() without filter='data' or member path validation permits Tar Slip and symlink escapes outside EXTRACT_DIR.",
        "tf.extractall(EXTRACT_DIR, filter='data')",
        """EXTRACT_DIR = Path("/var/app/imports").resolve()

@router.post("/api/archives/untar")
def unpack_tar(archive: UploadFile):
    with tarfile.open(fileobj=archive.file) as tf:
        tf.extractall(EXTRACT_DIR, filter="data")
    return {"extracted": True}""",
        "Applies Python tarfile filter='data' to block path traversal, absolute members, and dangerous links.",
    ),
    (
        """EXPORT_DIR = "/srv/exports"

@router.get("/api/exports/{filename:path}")
def download_export(filename: str):
    normalized = os.path.normpath(os.path.join(EXPORT_DIR, filename))
    return FileResponse(normalized)""",
        'PATH_TRAVERSAL',
        "os.path.normpath collapses '../' segments but never checks that the resulting path remains inside EXPORT_DIR.",
        'target = (Path(EXPORT_DIR) / filename).resolve()\nif not target.is_relative_to(Path(EXPORT_DIR).resolve()): raise HTTPException(400)',
        """EXPORT_DIR = Path("/srv/exports").resolve()

@router.get("/api/exports/{filename:path}")
def download_export(filename: str):
    target = (EXPORT_DIR / filename).resolve()
    if not target.is_relative_to(EXPORT_DIR) or not target.is_file():
        raise HTTPException(400)
    return FileResponse(target)""",
        'Resolves target path and enforces is_relative_to(EXPORT_DIR) before serving.',
    ),
    (
        """THEMES_DIR = "/opt/web/themes"

@router.get("/api/themes/{theme}/css")
async def get_theme_css(theme: str):
    async with aiofiles.open(f"{THEMES_DIR}/{theme}/main.css", "r") as f:
        return PlainTextResponse(await f.read())""",
        'PATH_TRAVERSAL',
        "Interpolates untrusted theme parameter into file path string before aiofiles.open, allowing '../' directory traversal.",
        "target = (Path(THEMES_DIR) / theme / 'main.css').resolve()\nif not target.is_relative_to(Path(THEMES_DIR).resolve()): raise HTTPException(400)",
        """THEMES_DIR = Path("/opt/web/themes").resolve()

@router.get("/api/themes/{theme}/css")
async def get_theme_css(theme: str):
    target = (THEMES_DIR / theme / "main.css").resolve()
    if not target.is_relative_to(THEMES_DIR) or not target.is_file():
        raise HTTPException(400)
    async with aiofiles.open(target, "r") as f:
        return PlainTextResponse(await f.read())""",
        'Canonicalizes target CSS path with .resolve() and enforces is_relative_to(THEMES_DIR).',
    ),
    (
        """UPLOAD_DIR = "/var/data/uploads"

@router.delete("/api/uploads/{file_name:path}")
def delete_upload(file_name: str, user: User = Depends(require_admin)):
    target = os.path.join(UPLOAD_DIR, file_name)
    os.remove(target)
    return {"deleted": file_name}""",
        'PATH_TRAVERSAL',
        'Passes untrusted file_name into os.path.join and os.remove, allowing arbitrary file deletion outside UPLOAD_DIR.',
        'target = (Path(UPLOAD_DIR) / file_name).resolve()\nif not target.is_relative_to(Path(UPLOAD_DIR).resolve()): raise HTTPException(400)',
        """UPLOAD_DIR = Path("/var/data/uploads").resolve()

@router.delete("/api/uploads/{file_name:path}")
def delete_upload(file_name: str, user: User = Depends(require_admin)):
    target = (UPLOAD_DIR / file_name).resolve()
    if not target.is_relative_to(UPLOAD_DIR) or not target.is_file():
        raise HTTPException(400)
    target.unlink()
    return {"deleted": target.name}""",
        'Resolves path and verifies containment within UPLOAD_DIR before unlinking the file.',
    ),
    (
        """RESTORE_DIR = Path("/var/app/restore")

@router.post("/api/backups/restore")
async def restore_backup(bundle: UploadFile):
    tmp = Path("/tmp") / f"{uuid4().hex}.tar.gz"
    tmp.write_bytes(await bundle.read())
    shutil.unpack_archive(tmp, RESTORE_DIR)
    return {"restored": True}""",
        'PATH_TRAVERSAL',
        'shutil.unpack_archive() extracts untrusted archives without validating member destinations, enabling archive path traversal.',
        "Open with tarfile.open(tmp) and call tf.extractall(RESTORE_DIR.resolve(), filter='data').",
        """RESTORE_DIR = Path("/var/app/restore").resolve()

@router.post("/api/backups/restore")
async def restore_backup(bundle: UploadFile):
    with tarfile.open(fileobj=bundle.file, mode="r:gz") as tf:
        tf.extractall(RESTORE_DIR, filter="data")
    return {"restored": True}""",
        "Replaces unchecked shutil.unpack_archive with tarfile.extractall(..., filter='data').",
    ),
    (
        """BASE_MANUALS = "/srv/manuals"

@router.get("/api/manuals")
def read_manual(lang: str = "en"):
    with open(BASE_MANUALS + "/" + lang + "/guide.md", "r") as f:
        return PlainTextResponse(f.read())""",
        'PATH_TRAVERSAL',
        'Concatenates untrusted query parameter lang directly into filesystem path without validation or canonical containment.',
        "Restrict lang with Literal['en', 'de', 'fr'] or verify (Path(BASE_MANUALS) / lang / 'guide.md').resolve().is_relative_to(Path(BASE_MANUALS).resolve()).",
        """BASE_MANUALS = Path("/srv/manuals").resolve()

@router.get("/api/manuals")
def read_manual(lang: Literal["en", "de", "fr"] = "en"):
    target = (BASE_MANUALS / lang / "guide.md").resolve()
    if not target.is_relative_to(BASE_MANUALS):
        raise HTTPException(400)
    return PlainTextResponse(target.read_text())""",
        'Restricts lang to a Literal allowlist and verifies canonical containment under BASE_MANUALS.',
    ),
    (
        """ATTACH_DIR = Path("/var/attachments")

@router.post("/api/attachments")
async def upload_attachment(folder: str, file: UploadFile):
    dest = ATTACH_DIR / folder / file.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(await file.read())
    return {"path": str(dest)}""",
        'PATH_TRAVERSAL',
        'Trusts both folder and file.filename directly in Path construction, permitting arbitrary directory creation and file write.',
        'Generate a UUID filename and validate (ATTACH_DIR.resolve() / folder / safe_name).resolve().is_relative_to(ATTACH_DIR.resolve()).',
        """ATTACH_DIR = Path("/var/attachments").resolve()

@router.post("/api/attachments")
async def upload_attachment(file: UploadFile):
    safe_name = f"{uuid4().hex}.bin"
    dest = ATTACH_DIR / safe_name
    dest.write_bytes(await file.read())
    return {"file_id": safe_name}""",
        'Ignores client-supplied folder and filename, writing only to a server-generated UUID path under ATTACH_DIR.',
    ),
    (
        """PDF_ROOT = Path("/srv/pdfs")

@router.get("/api/invoices/pdf")
def fetch_invoice_pdf(filename: str):
    if filename.startswith("/"):
        raise HTTPException(400)
    return FileResponse(PDF_ROOT / filename)""",
        'PATH_TRAVERSAL',
        "Blocking only leading '/' does not prevent relative '../' traversal or symlink escape from PDF_ROOT.",
        'target = (PDF_ROOT / filename).resolve()\nif not target.is_relative_to(PDF_ROOT.resolve()): raise HTTPException(400)',
        """PDF_ROOT = Path("/srv/pdfs").resolve()

@router.get("/api/invoices/pdf")
def fetch_invoice_pdf(filename: str):
    target = (PDF_ROOT / filename).resolve()
    if not target.is_relative_to(PDF_ROOT) or not target.is_file():
        raise HTTPException(400)
    return FileResponse(target)""",
        'Canonicalizes the combined path with .resolve() and checks is_relative_to(PDF_ROOT).',
    ),
    (
        """CERT_DIR = Path("/etc/app/public-certs")

@router.get("/api/certs/{name}")
def read_cert(name: str):
    return PlainTextResponse(CERT_DIR.joinpath(name).read_text())""",
        'PATH_TRAVERSAL',
        "joinpath(name) on untrusted input allows reading arbitrary files via '../' or absolute paths.",
        'target = CERT_DIR.joinpath(name).resolve()\nif not target.is_relative_to(CERT_DIR.resolve()): raise HTTPException(400)',
        """CERT_DIR = Path("/etc/app/public-certs").resolve()

@router.get("/api/certs/{name}")
def read_cert(name: str):
    target = CERT_DIR.joinpath(name).resolve()
    if not target.is_relative_to(CERT_DIR) or not target.is_file():
        raise HTTPException(400)
    return PlainTextResponse(target.read_text())""",
        'Resolves CERT_DIR.joinpath(name) and enforces strict containment within CERT_DIR.',
    ),
    (
        """PLUGINS_DIR = Path("/opt/app/plugins").resolve()

@router.post("/api/plugins/upload")
def upload_plugin(bundle: UploadFile):
    with zipfile.ZipFile(bundle.file) as zf:
        for member in zf.infolist():
            clean = member.filename.lstrip("/")
            dest = PLUGINS_DIR / clean
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
    return {"installed": True}""",
        'PATH_TRAVERSAL',
        "Stripping only leading '/' from zip member names still allows '../../' Zip Slip writes outside PLUGINS_DIR.",
        'dest = (PLUGINS_DIR / member.filename).resolve()\nif not dest.is_relative_to(PLUGINS_DIR): raise HTTPException(400)',
        """PLUGINS_DIR = Path("/opt/app/plugins").resolve()

@router.post("/api/plugins/upload")
def upload_plugin(bundle: UploadFile):
    with zipfile.ZipFile(bundle.file) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            dest = (PLUGINS_DIR / member.filename).resolve()
            if not dest.is_relative_to(PLUGINS_DIR):
                raise HTTPException(400, "Unsafe archive entry")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
    return {"installed": True}""",
        'Canonicalizes each zip entry destination and verifies is_relative_to(PLUGINS_DIR) before writing.',
    ),
    (
        """MEDIA_DIR = Path("/srv/media").resolve()
ALLOWED_SUBDIRS = {"images", "videos"}

@router.get("/api/media/{subdir}/{item:path}")
def get_media(subdir: str, item: str):
    if subdir not in ALLOWED_SUBDIRS:
        raise HTTPException(400)
    return FileResponse(MEDIA_DIR / subdir / item)""",
        'PATH_TRAVERSAL',
        "Validates subdir against ALLOWED_SUBDIRS but passes untrusted item directly into Path, permitting '../' escape.",
        'target = (MEDIA_DIR / subdir / item).resolve()\nif not target.is_relative_to(MEDIA_DIR / subdir): raise HTTPException(400)',
        """MEDIA_DIR = Path("/srv/media").resolve()
ALLOWED_SUBDIRS = {"images", "videos"}

@router.get("/api/media/{subdir}/{item:path}")
def get_media(subdir: str, item: str):
    if subdir not in ALLOWED_SUBDIRS:
        raise HTTPException(400)
    subdir_root = (MEDIA_DIR / subdir).resolve()
    target = (subdir_root / item).resolve()
    if not target.is_relative_to(subdir_root) or not target.is_file():
        raise HTTPException(400)
    return FileResponse(target)""",
        'Enforces both subdir allowlist and canonical containment of target within subdir_root.',
    ),
    (
        """NOTES_DIR = "/var/app/notes"

@router.put("/api/notes/file")
def save_note_file(payload: NoteFileIn):
    target = os.path.join(NOTES_DIR, payload.rel_path)
    Path(target).write_text(payload.body, encoding="utf-8")
    return {"saved": True}""",
        'PATH_TRAVERSAL',
        'Writes user-controlled body to os.path.join(NOTES_DIR, payload.rel_path) without containment validation, allowing arbitrary file overwrite.',
        'target = (Path(NOTES_DIR) / payload.rel_path).resolve()\nif not target.is_relative_to(Path(NOTES_DIR).resolve()): raise HTTPException(400)',
        """NOTES_DIR = Path("/var/app/notes").resolve()

@router.put("/api/notes/file")
def save_note_file(payload: NoteFileIn):
    target = (NOTES_DIR / payload.rel_path).resolve()
    if not target.is_relative_to(NOTES_DIR):
        raise HTTPException(400)
    target.write_text(payload.body, encoding="utf-8")
    return {"saved": True}""",
        'Canonicalizes payload.rel_path and verifies target.is_relative_to(NOTES_DIR) prior to writing.',
    ),
    (
        """SNAP_DIR = Path("/srv/snapshots")

@router.get("/api/snapshots/{snap:path}")
def read_snapshot(snap: str):
    if "../" in snap or "\\\\" in snap:
        raise HTTPException(400)
    return FileResponse(SNAP_DIR / snap)""",
        'PATH_TRAVERSAL',
        "Checking only for '../' and backslashes misses absolute paths like '/etc/passwd' that override SNAP_DIR in Path division.",
        'target = (SNAP_DIR / snap).resolve()\nif not target.is_relative_to(SNAP_DIR.resolve()): raise HTTPException(400)',
        """SNAP_DIR = Path("/srv/snapshots").resolve()

@router.get("/api/snapshots/{snap:path}")
def read_snapshot(snap: str):
    target = (SNAP_DIR / snap).resolve()
    if not target.is_relative_to(SNAP_DIR) or not target.is_file():
        raise HTTPException(400)
    return FileResponse(target)""",
        'Resolves combined path and checks is_relative_to(SNAP_DIR) instead of substring blocklists.',
    ),
    (
        """LOCALE_DIR = Path("/app/i18n")

@router.get("/api/locales/{locale}")
def get_locale_bundle(locale: str):
    bundle = LOCALE_DIR / f"{locale}.json"
    return json.loads(bundle.read_text(encoding="utf-8"))""",
        'PATH_TRAVERSAL',
        'Interpolates untrusted locale directly into file path without character allowlist or canonical containment check.',
        "Validate locale with re.fullmatch(r'[a-z]{2}(-[A-Z]{2})?', locale) and verify bundle.resolve().is_relative_to(LOCALE_DIR.resolve()).",
        """LOCALE_DIR = Path("/app/i18n").resolve()

@router.get("/api/locales/{locale}")
def get_locale_bundle(locale: str):
    if not re.fullmatch(r"[a-z]{2}(-[A-Z]{2})?", locale):
        raise HTTPException(400)
    bundle = (LOCALE_DIR / f"{locale}.json").resolve()
    if not bundle.is_relative_to(LOCALE_DIR) or not bundle.is_file():
        raise HTTPException(404)
    return json.loads(bundle.read_text(encoding="utf-8"))""",
        'Enforces strict locale regex allowlist and canonical is_relative_to(LOCALE_DIR) check.',
    ),
    (
        """DOWNLOAD_DIR = "/data/downloads"

@router.get("/api/downloads/stream")
def stream_download(path: str):
    full_path = os.path.join(DOWNLOAD_DIR, path)
    return StreamingResponse(open(full_path, "rb"), media_type="application/octet-stream")""",
        'PATH_TRAVERSAL',
        'Streams arbitrary filesystem files via os.path.join(DOWNLOAD_DIR, path) without canonical containment validation.',
        'target = (Path(DOWNLOAD_DIR) / path).resolve()\nif not target.is_relative_to(Path(DOWNLOAD_DIR).resolve()): raise HTTPException(400)',
        """DOWNLOAD_DIR = Path("/data/downloads").resolve()

@router.get("/api/downloads/stream")
def stream_download(path: str):
    target = (DOWNLOAD_DIR / path).resolve()
    if not target.is_relative_to(DOWNLOAD_DIR) or not target.is_file():
        raise HTTPException(400)
    return FileResponse(target, media_type="application/octet-stream")""",
        'Resolves target path and confirms containment under DOWNLOAD_DIR before streaming.',
    ),
    (
        """CFG_DIR = "/etc/service/configs"

@router.post("/api/configs/save")
def save_config(name: str, body: str = Body(...)):
    dest = os.path.abspath(os.path.join(CFG_DIR, name))
    if not dest.startswith(CFG_DIR):
        raise HTTPException(403)
    Path(dest).write_text(body)
    return {"ok": True}""",
        'PATH_TRAVERSAL',
        "dest.startswith('/etc/service/configs') lacks path-boundary checking, allowing writes to sibling directories like '/etc/service/configs_bak/x'.",
        'dest = (Path(CFG_DIR) / name).resolve()\nif not dest.is_relative_to(Path(CFG_DIR).resolve()): raise HTTPException(403)',
        """CFG_DIR = Path("/etc/service/configs").resolve()

@router.post("/api/configs/save")
def save_config(name: str, body: str = Body(...)):
    dest = (CFG_DIR / name).resolve()
    if not dest.is_relative_to(CFG_DIR):
        raise HTTPException(403)
    dest.write_text(body)
    return {"ok": True}""",
        'Uses Path.resolve() and is_relative_to(CFG_DIR) to prevent sibling-prefix and symlink escapes.',
    ),
    # =========================================================================
    # 3. SSRF (24 pairs)
    # =========================================================================
    (
        """@app.post("/api/webhooks/test")
async def test_webhook(target_url: str):
    async with httpx.AsyncClient() as client:
        resp = await client.get(target_url)
    return {"status": resp.status_code}""",
        'SSRF',
        'Passes arbitrary user-supplied target_url directly to httpx.AsyncClient.get(), allowing requests to internal services or cloud metadata (169.254.169.254).',
        'Validate scheme/host allowlist, resolve DNS, reject private/loopback/link-local IPs via ipaddress, and disable redirects.',
        """ALLOWED_HOSTS = {"hooks.slack.com", "discord.com"}

@app.post("/api/webhooks/test")
async def test_webhook(target_url: str):
    parsed = urllib.parse.urlsplit(target_url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise HTTPException(400, "Disallowed host")
    async with httpx.AsyncClient(follow_redirects=False) as client:
        resp = await client.get(target_url)
    return {"status": resp.status_code}""",
        'Enforces HTTPS scheme, strict hostname allowlist, and disables HTTP redirects.',
    ),
    (
        """@app.get("/api/proxy")
async def fetch_partner(url: str):
    if not url.startswith("https://api.partner.com"):
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        r = await client.get(url)
    return r.json()""",
        'SSRF',
        "startswith('https://api.partner.com') is bypassed by 'https://api.partner.com.attacker.tld' or open redirects.",
        "parsed = urllib.parse.urlsplit(url)\nif parsed.scheme != 'https' or parsed.hostname != 'api.partner.com': raise HTTPException(400)",
        """@app.get("/api/proxy")
async def fetch_partner(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "api.partner.com":
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.get(url)
    return r.json()""",
        'Parses URL via urlsplit to compare exact hostname and disables redirect following.',
    ),
    (
        """@app.post("/api/preview-image")
def fetch_image(image_url: HttpUrl):
    resp = requests.get(str(image_url), timeout=5)
    return Response(content=resp.content, media_type="image/png")""",
        'SSRF',
        'Pydantic HttpUrl only validates URL syntax; requests.get still reaches localhost, RFC1918 subnets, and link-local metadata endpoints.',
        'Resolve hostname via socket.getaddrinfo and verify all IPs have ip.is_global == True before connecting, with allow_redirects=False.',
        """def ensure_public_host(hostname: str) -> None:
    for info in socket.getaddrinfo(hostname, None):
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise HTTPException(400, "Non-public IP blocked")

@app.post("/api/preview-image")
def fetch_image(image_url: HttpUrl):
    ensure_public_host(image_url.host)
    resp = requests.get(str(image_url), timeout=5, allow_redirects=False)
    return Response(content=resp.content, media_type="image/png")""",
        'Resolves host DNS and blocks non-global IP ranges (private, loopback, link-local) and redirects.',
    ),
    (
        """@app.get("/api/fetch-feed")
async def fetch_feed(domain: str):
    if "127.0.0.1" in domain or "localhost" in domain:
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        return (await client.get(f"http://{domain}/rss.xml")).text""",
        'SSRF',
        "String blocklist on '127.0.0.1'/'localhost' is bypassed via 0.0.0.0, [::1], decimal IP 2130706433, 169.254.169.254, or DNS rebinding.",
        'Resolve host and enforce ipaddress.ip_address(addr).is_global for every resolved address.',
        """@app.get("/api/fetch-feed")
async def fetch_feed(domain: str):
    for info in socket.getaddrinfo(domain, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return (await client.get(f"https://{domain}/rss.xml")).text""",
        'Validates resolved IP addresses with ipaddress.is_global instead of fragile hostname string blocklists.',
    ),
    (
        """@app.post("/api/import-openapi")
async def import_spec(spec_url: str):
    parsed = urllib.parse.urlsplit(spec_url)
    if parsed.hostname in {"localhost", "127.0.0.1"}:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        r = await client.get(spec_url)
    return r.json()""",
        'SSRF',
        'follow_redirects=True allows an external attacker URL to 302-redirect into internal IPs, and hostname check misses 169.254.169.254 / private CIDR.',
        'Set follow_redirects=False and verify every resolved IP satisfies ip.is_global.',
        """@app.post("/api/import-openapi")
async def import_spec(spec_url: str):
    parsed = urllib.parse.urlsplit(spec_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.get(spec_url)
    return r.json()""",
        'Enforces HTTPS, checks ip.is_global on resolved addresses, and disables redirect following.',
    ),
    (
        """@app.post("/api/callback")
async def trigger_callback(host: str, path: str):
    url = f"https://{host}/{path.lstrip('/')}"
    async with httpx.AsyncClient() as client:
        return (await client.post(url)).status_code""",
        'SSRF',
        "User-controlled host allows arbitrary outbound requests and userinfo injection (e.g., host='evil.com#@trusted.com').",
        'Restrict host to an explicit allowlist dictionary mapped to server-controlled base URLs.',
        """PARTNER_BASES = {"acme": "https://api.acme.example", "globex": "https://hooks.globex.example"}

@app.post("/api/callback")
async def trigger_callback(partner: str, path: str):
    base = PARTNER_BASES.get(partner)
    if not base or ".." in path:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return (await client.post(f"{base}/{path.lstrip('/')}")).status_code""",
        'Maps logical partner key to fixed server-side base URL, eliminating arbitrary host SSRF.',
    ),
    (
        """@app.get("/api/metadata-check")
async def check_health(endpoint: str):
    ip = ipaddress.ip_address(urllib.parse.urlsplit(endpoint).hostname)
    if ip.is_private:
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        return (await client.get(endpoint)).status_code""",
        'SSRF',
        'Checking only ip.is_private misses loopback (127.0.0.1), link-local (169.254.169.254), and multicast ranges.',
        'Use ip.is_global (which excludes private, loopback, link-local, and reserved blocks).',
        """@app.get("/api/metadata-check")
async def check_health(endpoint: str):
    parsed = urllib.parse.urlsplit(endpoint)
    ip = ipaddress.ip_address(parsed.hostname)
    if parsed.scheme != "https" or not ip.is_global:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return (await client.get(endpoint)).status_code""",
        'Uses ip.is_global to reject loopback, link-local, and private addresses simultaneously.',
    ),
    (
        """@app.post("/api/render-pdf")
async def render_from_url(source_url: str):
    parsed = urllib.parse.urlsplit(source_url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        html = (await client.get(source_url)).text
    return {"length": len(html)}""",
        'SSRF',
        'Validates only http/https scheme without restricting destination IP or hostname, exposing internal network services.',
        'Resolve parsed.hostname and reject any non-global IP address with follow_redirects=False.',
        """@app.post("/api/render-pdf")
async def render_from_url(source_url: str):
    parsed = urllib.parse.urlsplit(source_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        html = (await client.get(source_url)).text
    return {"length": len(html)}""",
        'Validates DNS resolution against ip.is_global and disables redirects before fetching.',
    ),
    (
        """@router.post("/api/scrape")
async def scrape_page(body: ScrapeIn):
    async with aiohttp.ClientSession() as session:
        async with session.get(body.url) as resp:
            return {"status": resp.status, "body": await resp.text()}""",
        'SSRF',
        'Passes untrusted body.url directly to aiohttp.ClientSession.get(), allowing requests to internal hosts and cloud metadata endpoints.',
        'Validate HTTPS scheme, resolve DNS and require ip.is_global for all addresses, and pass allow_redirects=False.',
        """@router.post("/api/scrape")
async def scrape_page(body: ScrapeIn):
    parsed = urllib.parse.urlsplit(body.url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with aiohttp.ClientSession() as session:
        async with session.get(body.url, allow_redirects=False) as resp:
            return {"status": resp.status, "body": await resp.text()}""",
        'Enforces HTTPS, checks ip.is_global on resolved IPs, and sets allow_redirects=False in aiohttp.',
    ),
    (
        """@router.get("/api/favicon")
def fetch_favicon(site_url: str):
    with urllib.request.urlopen(site_url, timeout=5) as resp:
        return Response(content=resp.read(), media_type="image/x-icon")""",
        'SSRF',
        'urllib.request.urlopen() accepts arbitrary schemes (including file://) and internal hosts without IP validation or redirect blocking.',
        'Validate https scheme + DNS ip.is_global and use httpx.get(..., follow_redirects=False) instead of urlopen.',
        """@router.get("/api/favicon")
def fetch_favicon(site_url: str):
    parsed = urllib.parse.urlsplit(site_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    resp = httpx.get(site_url, timeout=5, follow_redirects=False)
    return Response(content=resp.content, media_type="image/x-icon")""",
        'Restricts scheme to HTTPS, validates resolved IPs via ip.is_global, and disables redirects.',
    ),
    (
        """@router.post("/api/avatar/import")
def import_avatar(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    resp = requests.get(url, timeout=5)
    return Response(content=resp.content, media_type="image/jpeg")""",
        'SSRF',
        'requests.get() defaults to allow_redirects=True, allowing a validated public host to 302-redirect into internal/metadata IPs.',
        'resp = requests.get(url, timeout=5, allow_redirects=False)',
        """@router.post("/api/avatar/import")
def import_avatar(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    resp = requests.get(url, timeout=5, allow_redirects=False)
    return Response(content=resp.content, media_type="image/jpeg")""",
        'Combines HTTPS and ip.is_global verification with allow_redirects=False to block redirect SSRF.',
    ),
    (
        """class PingRequest(BaseModel):
    endpoint: AnyHttpUrl

@router.post("/api/integrations/ping")
async def ping_integration(body: PingRequest):
    async with httpx.AsyncClient(timeout=5) as client:
        r = await client.post(str(body.endpoint), json={"event": "ping"})
    return {"code": r.status_code}""",
        'SSRF',
        'AnyHttpUrl validates URL syntax only and permits requests to localhost, RFC1918 networks, and cloud metadata IPs.',
        'Resolve body.endpoint.host and verify ip.is_global for all addresses with follow_redirects=False.',
        """class PingRequest(BaseModel):
    endpoint: AnyHttpUrl

@router.post("/api/integrations/ping")
async def ping_integration(body: PingRequest):
    if body.endpoint.scheme != "https" or not body.endpoint.host:
        raise HTTPException(400)
    for info in socket.getaddrinfo(body.endpoint.host, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
        r = await client.post(str(body.endpoint), json={"event": "ping"})
    return {"code": r.status_code}""",
        'Enforces HTTPS, DNS ip.is_global validation, and follow_redirects=False on Pydantic AnyHttpUrl.',
    ),
    (
        """@router.get("/api/rss/proxy")
async def proxy_rss(feed_url: str):
    parsed = urllib.parse.urlsplit(feed_url)
    if not parsed.hostname or not parsed.hostname.endswith("trusted.com"):
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        return (await client.get(feed_url)).text""",
        'SSRF',
        "endswith('trusted.com') without leading dot or exact match is bypassed by attacker domain 'eviltrusted.com'.",
        "Use exact hostname allowlist parsed.hostname in {'feeds.trusted.com', 'trusted.com'} with HTTPS and follow_redirects=False.",
        """ALLOWED_FEED_HOSTS = {"feeds.trusted.com", "trusted.com"}

@router.get("/api/rss/proxy")
async def proxy_rss(feed_url: str):
    parsed = urllib.parse.urlsplit(feed_url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_FEED_HOSTS:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return (await client.get(feed_url)).text""",
        'Compares parsed hostname against an exact allowlist set with HTTPS and redirects disabled.',
    ),
    (
        """@router.post("/api/oembed")
async def fetch_oembed(provider: str, item_url: str):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"https://{provider}/oembed", params={"url": item_url})
    return r.json()""",
        'SSRF',
        'Interpolating user-controlled provider directly into the URL authority allows arbitrary internal/external host requests.',
        'Map provider through a fixed allowlist dictionary of server-controlled oEmbed endpoint URLs.',
        """OEMBED_PROVIDERS = {
    "youtube": "https://www.youtube.com/oembed",
    "vimeo": "https://vimeo.com/api/oembed.json",
}

@router.post("/api/oembed")
async def fetch_oembed(provider: str, item_url: str):
    endpoint = OEMBED_PROVIDERS.get(provider)
    if not endpoint:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.get(endpoint, params={"url": item_url})
    return r.json()""",
        'Restricts outbound destination to a server-controlled allowlist dictionary of provider URLs.',
    ),
    (
        """@router.get("/api/check-link")
async def check_link(url: str):
    parsed = urllib.parse.urlsplit(url)
    for info in socket.getaddrinfo(parsed.hostname, None):
        if ipaddress.ip_address(info[4][0]).is_loopback:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return {"ok": (await client.head(url)).status_code < 400}""",
        'SSRF',
        'Blocking only is_loopback still permits RFC1918 private subnets (10.0.0.0/8, 192.168.0.0/16) and link-local cloud metadata (169.254.169.254).',
        'Check if not ipaddress.ip_address(info[4][0]).is_global: raise HTTPException(400) and enforce https scheme.',
        """@router.get("/api/check-link")
async def check_link(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return {"ok": (await client.head(url)).status_code < 400}""",
        'Enforces HTTPS and rejects all non-global IP addresses before sending the HEAD request.',
    ),
    (
        """@router.post("/api/graphql/introspect")
async def introspect_schema(request: Request):
    target = request.headers.get("X-Target-Url")
    async with httpx.AsyncClient() as client:
        r = await client.post(target, json={"query": "{ __schema { types { name } } }"})
    return r.json()""",
        'SSRF',
        'Reads untrusted X-Target-Url header and issues an outbound POST request without host allowlist or IP validation.',
        'Validate scheme/host against an explicit allowlist or resolve DNS with ip.is_global and follow_redirects=False.',
        """ALLOWED_GQL_HOSTS = {"api.github.com", "countries.trevorblades.com"}

@router.post("/api/graphql/introspect")
async def introspect_schema(request: Request):
    target = request.headers.get("X-Target-Url", "")
    parsed = urllib.parse.urlsplit(target)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_GQL_HOSTS:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.post(target, json={"query": "{ __schema { types { name } } }"})
    return r.json()""",
        'Restricts X-Target-Url to HTTPS and an explicit ALLOWED_GQL_HOSTS set with redirects disabled.',
    ),
    (
        """@router.post("/api/images/resize")
async def resize_remote_image(src_url: str):
    if "169.254.169.254" in src_url:
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        data = (await client.get(src_url)).content
    return {"bytes": len(data)}""",
        'SSRF',
        "Substring check for '169.254.169.254' fails against localhost, private IPs, hex/decimal IP encodings, and DNS aliases.",
        'Enforce HTTPS, resolve parsed.hostname, require ip.is_global for every address, and disable redirects.',
        """@router.post("/api/images/resize")
async def resize_remote_image(src_url: str):
    parsed = urllib.parse.urlsplit(src_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        data = (await client.get(src_url)).content
    return {"bytes": len(data)}""",
        'Validates HTTPS scheme, checks ip.is_global on all DNS answers, and disables redirect following.',
    ),
    (
        """@router.post("/api/webhooks/register")
async def register_webhook(callback_url: str):
    if not callback_url.startswith("https://"):
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        r = await client.post(callback_url, json={"challenge": "verify"})
    return {"verified": r.status_code == 200}""",
        'SSRF',
        'Checks only the https:// prefix and enables follow_redirects=True, allowing outbound requests to internal services.',
        'Parse URL, resolve DNS to verify ip.is_global for every address, and set follow_redirects=False.',
        """@router.post("/api/webhooks/register")
async def register_webhook(callback_url: str):
    parsed = urllib.parse.urlsplit(callback_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.post(callback_url, json={"challenge": "verify"})
    return {"verified": r.status_code == 200}""",
        'Enforces HTTPS, resolves DNS against ip.is_global, and disables HTTP redirects.',
    ),
    (
        """@router.get("/api/docs/fetch")
def fetch_service_spec(service_host: str, port: int = 8000):
    resp = requests.get(f"http://{service_host}:{port}/openapi.json", timeout=3)
    return resp.json()""",
        'SSRF',
        'Accepts user-controlled service_host and port, enabling internal network reconnaissance and port scanning.',
        'Select target from a fixed server-side dictionary of permitted service URLs.',
        """SERVICE_SPEC_URLS = {
    "billing": "https://billing.internal/openapi.json",
    "inventory": "https://inventory.internal/openapi.json",
}

@router.get("/api/docs/fetch")
def fetch_service_spec(service: Literal["billing", "inventory"]):
    resp = requests.get(SERVICE_SPEC_URLS[service], timeout=3, allow_redirects=False)
    return resp.json()""",
        'Replaces user-supplied host/port with a Literal-keyed server allowlist and disables redirects.',
    ),
    (
        """@router.post("/api/translate/url")
async def fetch_for_translation(url: str):
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc in {"localhost", "127.0.0.1"}:
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        return {"text": (await client.get(url)).text}""",
        'SSRF',
        "Comparing parsed.netloc to {'localhost', '127.0.0.1'} is bypassed by explicit ports ('127.0.0.1:8080'), IPv6 '[::1]', and private IPs.",
        'Parse with urlsplit, require https, check ip.is_global on all resolved IPs, and set follow_redirects=False.',
        """@router.post("/api/translate/url")
async def fetch_for_translation(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return {"text": (await client.get(url)).text}""",
        'Validates HTTPS scheme, checks resolved IPs with ip.is_global, and disables redirects.',
    ),
    (
        """@router.get("/api/status/remote")
async def probe_remote(target: str):
    async with aiohttp.ClientSession() as session:
        async with session.head(target) as resp:
            return {"status": resp.status}""",
        'SSRF',
        'Sends arbitrary HEAD requests via aiohttp to user-controlled target without scheme, host, or IP validation.',
        'Validate target against HTTPS allowlist or resolve DNS with ip.is_global and pass allow_redirects=False.',
        """ALLOWED_STATUS_HOSTS = {"status.github.com", "status.stripe.com"}

@router.get("/api/status/remote")
async def probe_remote(target: str):
    parsed = urllib.parse.urlsplit(target)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_STATUS_HOSTS:
        raise HTTPException(400)
    async with aiohttp.ClientSession() as session:
        async with session.head(target, allow_redirects=False) as resp:
            return {"status": resp.status}""",
        'Restricts target to HTTPS and an explicit ALLOWED_STATUS_HOSTS set with allow_redirects=False.',
    ),
    (
        """@router.post("/api/svg/fetch")
async def fetch_svg(svg_url: str):
    parsed = urllib.parse.urlsplit(svg_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname == "metadata.google.internal":
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        return Response(content=(await client.get(svg_url)).content, media_type="image/svg+xml")""",
        'SSRF',
        'Blocklisting only metadata.google.internal leaves 169.254.169.254, localhost, and internal RFC1918 hosts reachable.',
        'Require https, resolve parsed.hostname, enforce ip.is_global on every resolved address, and disable redirects.',
        """@router.post("/api/svg/fetch")
async def fetch_svg(svg_url: str):
    parsed = urllib.parse.urlsplit(svg_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False) as client:
        return Response(content=(await client.get(svg_url)).content, media_type="image/svg+xml")""",
        'Enforces HTTPS, verifies ip.is_global on resolved DNS records, and disables redirects.',
    ),
    (
        """@router.post("/api/data/pull")
def pull_remote_json(req_url: str):
    if not re.match(r"^https?://", req_url):
        raise HTTPException(400)
    with urllib.request.urlopen(req_url, timeout=3) as resp:
        return json.loads(resp.read())""",
        'SSRF',
        "Regex prefix check '^https?://' does not restrict private/link-local IPs or prevent urllib.request.urlopen from following redirects internally.",
        'Validate HTTPS + DNS ip.is_global and use httpx.get(req_url, follow_redirects=False).',
        """@router.post("/api/data/pull")
def pull_remote_json(req_url: str):
    parsed = urllib.parse.urlsplit(req_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    resp = httpx.get(req_url, timeout=3, follow_redirects=False)
    return resp.json()""",
        'Checks HTTPS scheme and ip.is_global on resolved addresses and uses httpx with follow_redirects=False.',
    ),
    (
        """@router.get("/api/mirror")
async def mirror_region(region: str):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"https://{region}.api.partner.com/v1/status")
    return r.json()""",
        'SSRF',
        "Interpolates unvalidated region into the URL authority; attacker can supply '169.254.169.254/latest#' to redirect the request host.",
        "Restrict region to Literal['us', 'eu', 'ap'] mapped to fixed base URLs with follow_redirects=False.",
        """REGION_ENDPOINTS = {
    "us": "https://us.api.partner.com/v1/status",
    "eu": "https://eu.api.partner.com/v1/status",
    "ap": "https://ap.api.partner.com/v1/status",
}

@router.get("/api/mirror")
async def mirror_region(region: Literal["us", "eu", "ap"]):
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.get(REGION_ENDPOINTS[region])
    return r.json()""",
        'Maps Literal region keys to fixed server-side URLs and disables redirects.',
    ),
    # =========================================================================
    # 4. DESERIALIZATION (24 pairs)
    # =========================================================================
    (
        """@app.post("/api/config/import")
async def import_yaml(request: Request):
    raw = await request.body()
    cfg = yaml.load(raw, Loader=yaml.Loader)
    return {"loaded_keys": list(cfg.keys())}""",
        'DESERIALIZATION',
        'yaml.load with yaml.Loader allows arbitrary Python object instantiation (!!python/object/apply) leading to RCE.',
        'cfg = yaml.safe_load(raw)',
        """@app.post("/api/config/import")
async def import_yaml(request: Request):
    raw = await request.body()
    cfg = yaml.safe_load(raw)
    if not isinstance(cfg, dict):
        raise HTTPException(400)
    return {"loaded_keys": list(cfg.keys())}""",
        'Uses yaml.safe_load to restrict parsing to basic YAML scalars, lists, and dicts.',
    ),
    (
        """@app.post("/api/session/restore")
def restore_session(cookie_b64: str):
    blob = base64.b64decode(cookie_b64)
    session_data = pickle.loads(blob)
    return {"user": session_data.get("user")}""",
        'DESERIALIZATION',
        'Unpickles base64-decoded user input via pickle.loads(), enabling arbitrary code execution on deserialization.',
        'Replace pickle with signed JSON (e.g., itsdangerous URLSafeTimedSerializer or JWT) and Pydantic validation.',
        """@app.post("/api/session/restore")
def restore_session(token: str):
    payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    return {"user": payload.get("sub")}""",
        'Uses cryptographically verified JWT with explicit algorithm allowlist instead of pickle.',
    ),
    (
        """@app.post("/api/workflow/load")
async def load_workflow(request: Request):
    text = (await request.body()).decode("utf-8")
    obj = jsonpickle.decode(text)
    return {"type": type(obj).__name__}""",
        'DESERIALIZATION',
        "jsonpickle.decode() instantiates arbitrary Python classes specified via 'py/object' keys in untrusted JSON.",
        'Parse with json.loads() and validate against a strict Pydantic BaseModel.',
        """class WorkflowSpec(BaseModel):
    name: str
    steps: list[str]

@app.post("/api/workflow/load")
def load_workflow(spec: WorkflowSpec):
    return {"name": spec.name, "count": len(spec.steps)}""",
        'Uses FastAPI/Pydantic strict schema validation rather than polymorphic object deserialization.',
    ),
    (
        """@app.post("/api/pipeline/yaml")
def parse_pipeline(payload: str = Body(..., media_type="text/plain")):
    data = yaml.unsafe_load(payload)
    return data""",
        'DESERIALIZATION',
        'yaml.unsafe_load executes arbitrary Python constructors embedded in untrusted YAML payload.',
        'data = yaml.safe_load(payload)',
        """@app.post("/api/pipeline/yaml")
def parse_pipeline(payload: str = Body(..., media_type="text/plain")):
    data = yaml.safe_load(payload)
    return data""",
        'Uses yaml.safe_load which disables custom Python tags and object construction.',
    ),
    (
        """@app.get("/api/cache/item/{key}")
def get_cached(key: str, r: Redis = Depends(get_redis)):
    raw = r.get(f"user_blob:{key}")
    if not raw:
        raise HTTPException(404)
    return pickle.loads(raw)""",
        'DESERIALIZATION',
        'Deserializes Redis cache entry with pickle.loads(); any cache poisoning or shared-Redis write yields RCE.',
        'Store and decode UTF-8 JSON with json.loads(raw) and Pydantic model_validate().',
        """@app.get("/api/cache/item/{key}")
def get_cached(key: str, r: Redis = Depends(get_redis)):
    raw = r.get(f"user_blob:{key}")
    if not raw:
        raise HTTPException(404)
    return CachedItem.model_validate_json(raw)""",
        'Validates cached bytes as JSON via Pydantic model_validate_json instead of pickle.',
    ),
    (
        """@app.post("/api/state/import")
def import_state(encoded: str):
    raw = zlib.decompress(base64.urlsafe_b64decode(encoded))
    return marshal.loads(raw)""",
        'DESERIALIZATION',
        'marshal.loads() on untrusted compressed bytes can execute arbitrary code objects and crash the interpreter.',
        'Use json.loads() with strict schema validation instead of marshal.',
        """@app.post("/api/state/import")
def import_state(encoded: str):
    raw = zlib.decompress(base64.urlsafe_b64decode(encoded), max_length=65536)
    return StateModel.model_validate_json(raw)""",
        'Enforces decompression size cap and parses JSON through Pydantic StateModel.',
    ),
    (
        """@app.post("/api/rules/upload")
async def upload_rules(file: UploadFile):
    content = await file.read()
    rules = yaml.load(content, Loader=yaml.FullLoader)
    return {"count": len(rules)}""",
        'DESERIALIZATION',
        'yaml.FullLoader still permits unsafe object construction gadgets in untrusted YAML uploads.',
        'rules = yaml.safe_load(content)',
        """@app.post("/api/rules/upload")
async def upload_rules(file: UploadFile):
    content = await file.read()
    rules = yaml.safe_load(content)
    return {"count": len(rules)}""",
        'Replaces yaml.FullLoader with yaml.safe_load for untrusted file uploads.',
    ),
    (
        """@app.post("/api/jobs/enqueue")
def enqueue_job(job_b64: str):
    job = dill.loads(base64.b64decode(job_b64))
    queue.put(job)
    return {"queued": True}""",
        'DESERIALIZATION',
        'dill.loads() deserializes arbitrary pickled functions and closures from untrusted input, causing immediate RCE.',
        'Accept declarative job parameters as a Pydantic model and dispatch to an allowlisted task function.',
        """class JobRequest(BaseModel):
    task: Literal["reindex", "cleanup"]
    target_id: int

@app.post("/api/jobs/enqueue")
def enqueue_job(job: JobRequest):
    queue.put(job.model_dump())
    return {"queued": True}""",
        'Accepts declarative Literal task names validated by Pydantic instead of serialized callables.',
    ),
    (
        """@router.post("/api/ml/predict")
def predict_from_model(model_file: UploadFile, features: str = Form(...)):
    clf = joblib.load(model_file.file)
    preds = clf.predict(json.loads(features))
    return {"predictions": preds.tolist()}""",
        'DESERIALIZATION',
        'joblib.load() uses pickle internally on the uploaded model_file, enabling arbitrary code execution.',
        'Do not deserialize user-uploaded pickle/joblib models; select from server-deployed models or load safe formats like ONNX.',
        """DEPLOYED_MODELS = {"churn_v1": churn_model, "fraud_v2": fraud_model}

@router.post("/api/ml/predict")
def predict_from_model(model_name: Literal["churn_v1", "fraud_v2"], features: list[list[float]]):
    clf = DEPLOYED_MODELS[model_name]
    preds = clf.predict(features)
    return {"predictions": preds.tolist()}""",
        'Selects from pre-deployed server-side models via Literal allowlist instead of deserializing uploaded joblib files.',
    ),
    (
        """@router.post("/api/weights/inspect")
async def inspect_checkpoint(checkpoint: UploadFile):
    raw = await checkpoint.read()
    state = torch.load(io.BytesIO(raw), weights_only=False)
    return {"keys": list(state.keys())}""",
        'DESERIALIZATION',
        'torch.load(..., weights_only=False) invokes pickle on untrusted checkpoint bytes, enabling RCE.',
        'state = torch.load(io.BytesIO(raw), weights_only=True)',
        """@router.post("/api/weights/inspect")
async def inspect_checkpoint(checkpoint: UploadFile):
    raw = await checkpoint.read()
    state = torch.load(io.BytesIO(raw), weights_only=True)
    return {"keys": list(state.keys())}""",
        'Uses torch.load with weights_only=True to prevent arbitrary pickle object execution.',
    ),
    (
        """@router.post("/api/arrays/import")
async def import_numpy(file: UploadFile):
    raw = await file.read()
    arr = np.load(io.BytesIO(raw), allow_pickle=True)
    return {"shape": list(arr.shape)}""",
        'DESERIALIZATION',
        'np.load(..., allow_pickle=True) unpickles object arrays from untrusted uploads, enabling arbitrary code execution.',
        'arr = np.load(io.BytesIO(raw), allow_pickle=False)',
        """@router.post("/api/arrays/import")
async def import_numpy(file: UploadFile):
    raw = await file.read()
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    return {"shape": list(arr.shape)}""",
        'Explicitly disables pickle deserialization via allow_pickle=False in np.load.',
    ),
    (
        """@router.post("/api/tasks/deserialize")
def submit_callable(payload_b64: str = Body(...)):
    fn = cloudpickle.loads(base64.b64decode(payload_b64))
    return {"result": fn()}""",
        'DESERIALIZATION',
        'cloudpickle.loads() executes arbitrary serialized Python callables supplied by the client.',
        'Accept a Pydantic schema with allowlisted Literal operation names instead of serialized callables.',
        """class TaskInput(BaseModel):
    op: Literal["sum", "mean"]
    values: list[float]

@router.post("/api/tasks/deserialize")
def submit_callable(body: TaskInput):
    res = sum(body.values) if body.op == "sum" else sum(body.values) / max(len(body.values), 1)
    return {"result": res}""",
        'Dispatches allowlisted declarative operations validated by Pydantic instead of cloudpickle.',
    ),
    (
        """@router.post("/api/profile/import")
def import_profile_blob(file: UploadFile):
    profile = pickle.load(file.file)
    return {"name": profile.get("name")}""",
        'DESERIALIZATION',
        'pickle.load() on an uploaded file stream executes arbitrary code embedded in pickle opcodes.',
        'profile = ProfileImport.model_validate_json(file.file.read())',
        """@router.post("/api/profile/import")
async def import_profile_blob(file: UploadFile):
    profile = ProfileImport.model_validate_json(await file.read())
    return {"name": profile.name}""",
        'Parses uploaded bytes as strict JSON via Pydantic model_validate_json instead of pickle.load.',
    ),
    (
        """@router.post("/api/settings/yaml")
async def load_settings(request: Request):
    text = (await request.body()).decode("utf-8")
    settings = yaml.load(text, Loader=yaml.UnsafeLoader)
    return {"updated": len(settings)}""",
        'DESERIALIZATION',
        'yaml.UnsafeLoader allows arbitrary Python tag evaluation and code execution on untrusted YAML.',
        'settings = yaml.safe_load(text)',
        """@router.post("/api/settings/yaml")
async def load_settings(request: Request):
    text = (await request.body()).decode("utf-8")
    settings = yaml.safe_load(text)
    if not isinstance(settings, dict):
        raise HTTPException(400)
    return {"updated": len(settings)}""",
        'Uses yaml.safe_load and validates the parsed result type.',
    ),
    (
        """@router.get("/api/preferences")
def read_preferences(prefs: str = Cookie(...)):
    data = pickle.loads(base64.urlsafe_b64decode(prefs))
    return {"theme": data.get("theme", "light")}""",
        'DESERIALIZATION',
        'Unpickles client-controlled Cookie value via pickle.loads(), allowing remote code execution via forged cookies.',
        'Store preferences in signed JSON or validate plain JSON with a Pydantic model.',
        """class PrefsModel(BaseModel):
    theme: Literal["light", "dark"] = "light"

@router.get("/api/preferences")
def read_preferences(prefs: str = Cookie(...)):
    data = PrefsModel.model_validate_json(base64.urlsafe_b64decode(prefs))
    return {"theme": data.theme}""",
        'Decodes cookie as validated JSON via Pydantic PrefsModel instead of pickle.',
    ),
    (
        """@router.post("/api/objects/hydrate")
def hydrate_object(payload: str = Body(..., media_type="application/json")):
    obj = jsonpickle.loads(payload)
    return {"keys": list(vars(obj).keys())}""",
        'DESERIALIZATION',
        'jsonpickle.loads() constructs arbitrary Python classes from untrusted JSON input, causing RCE.',
        'obj = HydrateSchema.model_validate_json(payload)',
        """class HydrateSchema(BaseModel):
    title: str
    tags: list[str]

@router.post("/api/objects/hydrate")
def hydrate_object(obj: HydrateSchema):
    return {"keys": list(obj.model_dump().keys())}""",
        'Replaces jsonpickle with static Pydantic schema deserialization.',
    ),
    (
        """@router.post("/api/batch/yaml")
async def parse_yaml_docs(file: UploadFile):
    content = await file.read()
    docs = list(yaml.load_all(content, Loader=yaml.Loader))
    return {"documents": len(docs)}""",
        'DESERIALIZATION',
        'yaml.load_all with yaml.Loader permits arbitrary Python object construction in multi-document YAML uploads.',
        'docs = list(yaml.safe_load_all(content))',
        """@router.post("/api/batch/yaml")
async def parse_yaml_docs(file: UploadFile):
    content = await file.read()
    docs = list(yaml.safe_load_all(content))
    return {"documents": len(docs)}""",
        'Uses yaml.safe_load_all to safely parse multi-document YAML uploads.',
    ),
    (
        """@router.post("/api/shelve/inspect")
async def inspect_shelve(db_file: UploadFile):
    tmp = Path("/tmp") / f"{uuid4().hex}.db"
    tmp.write_bytes(await db_file.read())
    with shelve.open(str(tmp)) as shelf:
        return {"items": dict(shelf)}""",
        'DESERIALIZATION',
        'shelve.open() deserializes stored values using pickle, enabling RCE when opening an untrusted uploaded database.',
        'Accept JSON or SQLite with explicit schema queries instead of Python shelve files.',
        """@router.post("/api/shelve/inspect")
async def inspect_shelve(json_file: UploadFile):
    data = json.loads((await json_file.read()).decode("utf-8"))
    if not isinstance(data, dict):
        raise HTTPException(400)
    return {"items": data}""",
        'Replaces pickle-backed shelve with plain UTF-8 JSON parsing and dict validation.',
    ),
    (
        """@router.post("/api/events/ingest")
async def ingest_compressed(request: Request):
    raw = zlib.decompress(await request.body())
    event = pickle.loads(raw)
    return {"event_id": event["id"]}""",
        'DESERIALIZATION',
        'Passes decompressed untrusted request bytes directly to pickle.loads(), allowing RCE.',
        'raw = zlib.decompress(await request.body(), max_length=65536); event = EventModel.model_validate_json(raw)',
        """@router.post("/api/events/ingest")
async def ingest_compressed(request: Request):
    raw = zlib.decompress(await request.body(), max_length=65536)
    event = EventModel.model_validate_json(raw)
    return {"event_id": event.id}""",
        'Caps decompressed payload size and parses JSON via Pydantic EventModel instead of pickle.',
    ),
    (
        """@router.post("/api/plugin/config")
async def parse_plugin_yaml(request: Request):
    text = (await request.body()).decode("utf-8")
    cfg = yaml.load(text, Loader=yaml.CLoader)
    return cfg""",
        'DESERIALIZATION',
        'yaml.CLoader is the C-accelerated equivalent of unsafe yaml.Loader and allows arbitrary Python object construction.',
        'cfg = yaml.load(text, Loader=yaml.CSafeLoader)',
        """@router.post("/api/plugin/config")
async def parse_plugin_yaml(request: Request):
    text = (await request.body()).decode("utf-8")
    cfg = yaml.load(text, Loader=yaml.CSafeLoader)
    return cfg""",
        'Uses yaml.CSafeLoader, disabling custom Python object instantiation tags.',
    ),
    (
        """@router.post("/api/session/unpack")
def unpack_session(hex_blob: str):
    payload = marshal.loads(bytes.fromhex(hex_blob))
    return {"sid": payload.get("sid")}""",
        'DESERIALIZATION',
        'marshal.loads() is unsafe on untrusted input and can execute code objects or trigger interpreter memory corruption.',
        'Parse signed JWT or validated JSON with SessionModel.model_validate_json().',
        """@router.post("/api/session/unpack")
def unpack_session(token: str):
    payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    return {"sid": payload.get("sid")}""",
        'Verifies a signed JWT token instead of unmarshaling untrusted bytecode payloads.',
    ),
    (
        """@router.post("/api/draft/restore")
def restore_draft(upload: UploadFile):
    draft = dill.load(upload.file)
    return {"title": draft.title}""",
        'DESERIALIZATION',
        'dill.load() unpickles arbitrary Python objects and functions from an uploaded file stream, causing RCE.',
        'draft = DraftModel.model_validate_json(upload.file.read())',
        """@router.post("/api/draft/restore")
async def restore_draft(upload: UploadFile):
    draft = DraftModel.model_validate_json(await upload.read())
    return {"title": draft.title}""",
        'Validates uploaded draft bytes as JSON via Pydantic DraftModel instead of dill.load.',
    ),
    (
        """@router.get("/api/queue/pop/{job_id}")
def pop_job(job_id: str, r: Redis = Depends(get_redis)):
    raw = r.get(f"job:{job_id}")
    if not raw:
        raise HTTPException(404)
    return cloudpickle.loads(raw)""",
        'DESERIALIZATION',
        'Deserializes Redis job payload using cloudpickle.loads(), turning any Redis write or cache tampering into RCE.',
        'return JobPayload.model_validate_json(raw)',
        """@router.get("/api/queue/pop/{job_id}")
def pop_job(job_id: str, r: Redis = Depends(get_redis)):
    raw = r.get(f"job:{job_id}")
    if not raw:
        raise HTTPException(404)
    return JobPayload.model_validate_json(raw)""",
        'Parses Redis payload as JSON via Pydantic JobPayload instead of cloudpickle.',
    ),
    (
        """@router.post("/api/filters/parse")
async def parse_filters(request: Request):
    docs = list(yaml.unsafe_load_all(await request.body()))
    return {"filters": docs}""",
        'DESERIALIZATION',
        'yaml.unsafe_load_all() evaluates arbitrary Python object tags across all documents in untrusted YAML input.',
        'docs = list(yaml.safe_load_all(await request.body()))',
        """@router.post("/api/filters/parse")
async def parse_filters(request: Request):
    docs = list(yaml.safe_load_all(await request.body()))
    return {"filters": docs}""",
        'Uses yaml.safe_load_all to block unsafe YAML constructors.',
    ),
]


# =============================================================================
# Standalone Hard-Negative SAFE endpoints (48 records)
# Teaches the model NOT to over-trigger on benign FastAPI code that uses
# db.get, FileResponse, httpx/requests, base64/zlib, or Depends() safely.
# Each tuple: (safe_code, safe_trace)
# =============================================================================
HARD_NEGATIVE_SAFE = [
    # --- Public / Authz-via-Depends safe patterns (12) ---
    (
        """@router.get("/public/products/{product_id}")
def get_public_product(product_id: int, db: Session = Depends(get_db)):
    product = db.scalar(select(Product).where(Product.id == product_id, Product.is_published == True))
    if not product:
        raise HTTPException(404)
    return product""",
        'Public catalog endpoint explicitly filters Product.is_published == True; no private user resource is exposed.',
    ),
    (
        """@router.get("/public/blog/{slug}")
async def read_blog_post(slug: str, db: AsyncSession = Depends(get_async_db)):
    post = await db.scalar(select(BlogPost).where(BlogPost.slug == slug, BlogPost.published == True))
    if not post:
        raise HTTPException(404)
    return post""",
        'Serves only published public blog posts filtered by BlogPost.published == True.',
    ),
    (
        """@router.get("/api/documents/{doc_id}")
def read_owned_document(doc: Document = Depends(get_owned_document)):
    return {"id": doc.id, "title": doc.title, "content": doc.content}""",
        'Delegates authentication and ownership enforcement to the get_owned_document FastAPI dependency.',
    ),
    (
        """@router.get("/api/admin/metrics")
def admin_metrics(_: User = Depends(require_admin), db: Session = Depends(get_db)):
    total_users = db.scalar(select(func.count(User.id)))
    return {"total_users": total_users}""",
        'Protects aggregate administrative metrics behind the require_admin dependency.',
    ),
    (
        """@router.get("/api/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {"id": current_user.id, "email": current_user.email, "role": current_user.role}""",
        "Returns only the authenticated principal's own profile without accepting an external user ID.",
    ),
    (
        """@router.post("/api/notes", status_code=201)
def create_note(body: NoteCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = Note(title=body.title, content=body.content, owner_id=user.id)
    db.add(note)
    db.commit()
    return note""",
        'Binds newly created Note.owner_id directly to authenticated user.id rather than client input.',
    ),
    (
        """@router.get("/api/orders")
async def list_my_orders(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    rows = await db.execute(select(Order).where(Order.customer_id == user.id))
    return rows.scalars().all()""",
        "Lists only orders scoped to the authenticated user's customer_id.",
    ),
    (
        """@app.get("/healthz")
def healthcheck():
    return {"status": "ok"}""",
        'Static healthcheck endpoint with no user input, file access, outbound network call, or private data.',
    ),
    (
        """@router.get("/api/org/members")
def list_org_members(org: Org = Depends(get_current_user_org), db: Session = Depends(get_db)):
    return db.scalars(select(Member).where(Member.org_id == org.id)).all()""",
        'Derives tenant scope from the verified get_current_user_org dependency.',
    ),
    (
        """@router.patch("/api/me/preferences")
async def update_my_prefs(
    body: PrefsUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db),
):
    user.locale = body.locale
    await db.commit()
    return {"locale": user.locale}""",
        'Updates preferences exclusively on the authenticated user principal.',
    ),
    (
        """@router.get("/public/faq/{article_id}")
def get_faq(article_id: int, db: Session = Depends(get_db)):
    article = db.get(FaqArticle, article_id)
    if not article or not article.is_public:
        raise HTTPException(404)
    return {"title": article.title, "body": article.body}""",
        'Checks article.is_public before returning public FAQ content.',
    ),
    (
        """@router.get("/api/projects/{project_id}")
def read_project(
    project_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = verify_project_access(db, project_id, user)
    return project""",
        'Enforces authorization via verify_project_access(db, project_id, user) before returning the project.',
    ),
    # --- File / Path safe patterns (12) ---
    (
        """TERMS_PDF = Path("/app/static/terms-of-service.pdf")

@router.get("/legal/terms")
def download_terms():
    return FileResponse(TERMS_PDF, media_type="application/pdf")""",
        'Serves a fixed server-controlled static file path with no user input.',
    ),
    (
        """QUARTERLY_REPORTS = {
    "q1": Path("/srv/public/reports/q1.pdf"),
    "q2": Path("/srv/public/reports/q2.pdf"),
    "q3": Path("/srv/public/reports/q3.pdf"),
}

@router.get("/public/quarterly/{quarter}")
def get_quarterly(quarter: Literal["q1", "q2", "q3"]):
    return FileResponse(QUARTERLY_REPORTS[quarter])""",
        'Maps a Literal allowlist key to hardcoded server-side Path objects, preventing path traversal.',
    ),
    (
        """class GuideName(str, Enum):
    quickstart = "quickstart.md"
    faq = "faq.md"

DOCS_DIR = Path("/srv/docs").resolve()

@router.get("/guides/{guide}")
def read_guide(guide: GuideName):
    return PlainTextResponse((DOCS_DIR / guide.value).read_text())""",
        'Constrains guide parameter via a fixed Enum of filenames under DOCS_DIR.',
    ),
    (
        """@router.get("/api/attachments/{attachment_id}")
def download_attachment(
    attachment_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    att = db.scalar(select(Attachment).where(Attachment.id == attachment_id, Attachment.owner_id == user.id))
    if not att:
        raise HTTPException(404)
    return FileResponse(att.internal_storage_path)""",
        'Looks up server-controlled storage path by integer ID scoped to authenticated owner_id == user.id.',
    ),
    (
        """UPLOAD_ROOT = Path("/var/app/uploads").resolve()

@router.post("/api/uploads")
async def upload_blob(file: UploadFile, user: User = Depends(get_current_user)):
    dest = UPLOAD_ROOT / f"{uuid4().hex}.dat"
    dest.write_bytes(await file.read())
    return {"id": dest.name}""",
        'Ignores client-supplied filename and writes to a server-generated UUID path under UPLOAD_ROOT.',
    ),
    (
        """SNIPPETS_DIR = Path("/srv/snippets").resolve()

@router.get("/api/snippets/{slug}")
async def read_snippet(slug: str):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", slug):
        raise HTTPException(400)
    target = (SNIPPETS_DIR / f"{slug}.txt").resolve()
    if not target.is_relative_to(SNIPPETS_DIR) or not target.is_file():
        raise HTTPException(404)
    async with aiofiles.open(target, "r") as f:
        return PlainTextResponse(await f.read())""",
        'Validates slug with a strict alphanumeric regex and checks canonical containment via is_relative_to.',
    ),
    (
        """IMPORT_ROOT = Path("/var/app/tar_imports").resolve()

@router.post("/api/datasets/tar")
def upload_dataset_tar(bundle: UploadFile, _: User = Depends(require_admin)):
    with tarfile.open(fileobj=bundle.file, mode="r:*") as tf:
        tf.extractall(IMPORT_ROOT, filter="data")
    return {"ok": True}""",
        "Restricts endpoint to admins and uses tarfile.extractall with filter='data' to block Tar Slip.",
    ),
    (
        """BANNER_PATH = Path("/etc/app/public_banner.txt")

@router.get("/public/banner")
def get_banner():
    return {"banner": BANNER_PATH.read_text(encoding="utf-8").strip()}""",
        'Reads a hardcoded server-side banner file with no user-controlled path component.',
    ),
    (
        """@router.get("/api/me/export.csv")
def export_my_csv(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Expense).where(Expense.user_id == user.id)).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    for r in rows:
        writer.writerow([r.id, r.amount])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")""",
        'Scopes Expense query to authenticated user.id and generates CSV in memory without touching the filesystem.',
    ),
    (
        """TMP_DIR = Path("/var/app/tmp").resolve()

@router.post("/api/images/checksum")
async def checksum_upload(file: UploadFile):
    data = await file.read()
    with tempfile.NamedTemporaryFile(dir=TMP_DIR, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        digest = hashlib.sha256(data).hexdigest()
    return {"sha256": digest}""",
        'Uses tempfile.NamedTemporaryFile inside TMP_DIR and never uses client-supplied file.filename.',
    ),
    (
        """@router.post("/api/bundles/manifest")
def read_zip_manifest(bundle: UploadFile):
    with zipfile.ZipFile(bundle.file) as zf:
        raw = zf.read("manifest.json")
    return json.loads(raw.decode("utf-8"))""",
        "Reads a single hardcoded 'manifest.json' entry in memory as JSON without extracting files to disk.",
    ),
    (
        """ASSET_MAP = {
    "logo": Path("/app/static/logo.svg"),
    "favicon": Path("/app/static/favicon.ico"),
}

@router.get("/public/brand/{asset_key}")
def get_brand_asset(asset_key: str):
    path = ASSET_MAP.get(asset_key)
    if not path:
        raise HTTPException(404)
    return FileResponse(path)""",
        'Resolves asset_key exclusively through a fixed server-side dictionary of static file paths.',
    ),
    # --- HTTP / Outbound-Request safe patterns (12) ---
    (
        """@router.get("/public/zen")
async def get_github_zen():
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get("https://api.github.com/zen")
    return {"quote": resp.text}""",
        'Calls a hardcoded external HTTPS URL with no user-controlled URL, host, or path parameters.',
    ),
    (
        """@router.get("/api/billing/customers/{customer_id}")
async def fetch_stripe_customer(customer_id: int, _: User = Depends(require_admin)):
    async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
        resp = await client.get(f"https://api.stripe.com/v1/customers/{customer_id}")
    return resp.json()""",
        'Uses a fixed HTTPS Stripe host with an integer path parameter (cannot alter host or scheme) and disables redirects.',
    ),
    (
        """@router.get("/api/weather")
async def lookup_weather(city: str):
    async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
        resp = await client.get("https://api.weather.example/v1/current", params={"q": city})
    return resp.json()""",
        'Sends user input solely as a query parameter to a hardcoded HTTPS API endpoint with redirects disabled.',
    ),
    (
        """ALERT_WEBHOOKS = {
    "ops": "https://hooks.slack.com/services/T000/B000/OPS",
    "sec": "https://hooks.slack.com/services/T000/B000/SEC",
}

@router.post("/api/alerts/{channel}")
async def send_alert(channel: Literal["ops", "sec"], text: str, _: User = Depends(require_admin)):
    async with httpx.AsyncClient(follow_redirects=False) as client:
        r = await client.post(ALERT_WEBHOOKS[channel], json={"text": text})
    return {"status": r.status_code}""",
        'Selects outbound webhook from a Literal-keyed constant dictionary with redirects disabled.',
    ),
    (
        """BILLING_SERVICE_URL = "https://billing.internal.example"

@router.get("/api/internal/billing-health")
async def billing_health(_: User = Depends(require_admin)):
    async with httpx.AsyncClient(timeout=3, follow_redirects=False) as client:
        r = await client.get(f"{BILLING_SERVICE_URL}/health")
    return {"ok": r.status_code == 200}""",
        'Requests a server-configured constant URL with no user-supplied input.',
    ),
    (
        """@router.post("/api/notify/slack")
def notify_slack(message: str, _: User = Depends(get_current_user)):
    resp = requests.post(
        "https://slack.com/api/chat.postMessage",
        json={"channel": "#alerts", "text": message},
        timeout=5,
        allow_redirects=False,
    )
    return {"ok": resp.ok}""",
        'Posts JSON body to a hardcoded Slack HTTPS endpoint with allow_redirects=False.',
    ),
    (
        """EXCHANGE_API = "https://api.frankfurter.app/latest"

@router.get("/api/rates/{currency}")
async def get_rate(currency: Literal["USD", "EUR", "GBP"]):
    async with aiohttp.ClientSession() as session:
        async with session.get(EXCHANGE_API, params={"from": currency}, allow_redirects=False) as resp:
            return await resp.json()""",
        'Calls a hardcoded HTTPS endpoint with a Literal-validated query parameter and redirects disabled.',
    ),
    (
        """ALLOWED_DOCS_HOSTS = {"docs.python.org", "fastapi.tiangolo.com"}

@router.get("/api/docs/title")
async def fetch_doc_title(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_DOCS_HOSTS:
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=False, timeout=5) as client:
        r = await client.get(url)
    return {"status": r.status_code}""",
        'Enforces HTTPS, exact hostname allowlist membership, and follow_redirects=False.',
    ),
    (
        """PARTNER_API = "https://partner.example.com/v2/items"

@router.get("/api/partner-item/{item_id}")
async def get_partner_item(item_id: UUID, _: User = Depends(get_current_user)):
    async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
        r = await client.get(PARTNER_API, params={"id": str(item_id)})
    return r.json()""",
        'Passes a typed UUID as a query parameter to a fixed server-controlled HTTPS endpoint.',
    ),
    (
        """AUDIT_SINK_URL = "https://siem.example.com/v1/events"

@router.post("/api/events/forward")
async def forward_event(event: AuditEvent, _: User = Depends(require_admin)):
    async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
        r = await client.post(AUDIT_SINK_URL, json=event.model_dump())
    return {"accepted": r.status_code == 202}""",
        'Forwards validated JSON payload exclusively to a hardcoded HTTPS sink URL.',
    ),
    (
        """JWKS_URL = "https://auth.example.com/.well-known/jwks.json"

@router.get("/api/auth/keys")
def fetch_jwks():
    resp = requests.get(JWKS_URL, timeout=5, allow_redirects=False)
    return resp.json()""",
        'Fetches public JWKS metadata from a constant HTTPS URL with no user input.',
    ),
    (
        """@router.post("/api/link/metadata")
async def fetch_link_meta(target_url: str):
    parsed = urllib.parse.urlsplit(target_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with aiohttp.ClientSession() as session:
        async with session.get(target_url, allow_redirects=False) as resp:
            return {"status": resp.status}""",
        'Validates HTTPS scheme, verifies ip.is_global for all resolved IPs, and disables redirects.',
    ),
    # --- Parsing / Deserialization safe patterns (12) ---
    (
        """class ItemCreate(BaseModel):
    name: str
    price: float

@router.post("/api/items")
def create_item(item: ItemCreate, user: User = Depends(get_current_user)):
    return {"owner": user.id, "item": item.model_dump()}""",
        'Uses standard FastAPI Pydantic JSON deserialization with no unsafe object loaders.',
    ),
    (
        """@router.post("/api/raw-json")
async def parse_raw_json(request: Request):
    payload = json.loads(await request.body())
    return PayloadSchema.model_validate(payload)""",
        'Parses request bytes with stdlib json.loads and validates via Pydantic PayloadSchema.',
    ),
    (
        """@router.post("/api/yaml/validate")
async def validate_yaml(file: UploadFile):
    parsed = yaml.safe_load(await file.read())
    if not isinstance(parsed, dict):
        raise HTTPException(400)
    return {"keys": sorted(parsed.keys())}""",
        'Uses yaml.safe_load to safely parse uploaded YAML without arbitrary object construction.',
    ),
    (
        """@router.post("/api/manifest/yaml")
async def parse_manifest(request: Request):
    doc = yaml.load(await request.body(), Loader=yaml.CSafeLoader)
    return {"ok": isinstance(doc, dict)}""",
        'Uses yaml.CSafeLoader, which only constructs basic safe YAML types.',
    ),
    (
        """@router.post("/api/tensors/verify")
async def verify_tensor_file(file: UploadFile):
    raw = await file.read()
    tensors = torch.load(io.BytesIO(raw), weights_only=True)
    return {"tensor_count": len(tensors)}""",
        'Loads PyTorch tensors with weights_only=True, preventing arbitrary pickle execution.',
    ),
    (
        """@router.post("/api/matrix/stats")
async def matrix_stats(file: UploadFile):
    raw = await file.read()
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    return {"mean": float(arr.mean()), "shape": list(arr.shape)}""",
        'Calls np.load with allow_pickle=False so untrusted .npy uploads cannot execute pickle payloads.',
    ),
    (
        """@router.post("/api/tuples/parse")
def parse_literal_tuple(expr: str = Body(..., media_type="text/plain")):
    val = ast.literal_eval(expr)
    if not isinstance(val, list):
        raise HTTPException(400)
    return {"length": len(val)}""",
        'Uses ast.literal_eval, which evaluates only Python literal containers/scalars without executing arbitrary code.',
    ),
    (
        """@router.post("/api/csv/preview")
async def preview_csv(file: UploadFile):
    text = (await file.read()).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    return {"rows": len(rows)}""",
        'Parses uploaded UTF-8 text as plain CSV via csv.DictReader with no unsafe deserialization.',
    ),
    (
        """@router.post("/api/toml/parse")
async def parse_toml(request: Request):
    text = (await request.body()).decode("utf-8")
    data = tomllib.loads(text)
    return {"sections": list(data.keys())}""",
        'Uses stdlib tomllib.loads, a data-only TOML parser that cannot instantiate arbitrary objects.',
    ),
    (
        """@router.post("/api/token/verify")
def verify_token(token: str):
    claims = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    return {"sub": claims.get("sub")}""",
        'Verifies a cryptographically signed JWT with an explicit algorithm allowlist.',
    ),
    (
        """@router.post("/api/payload/b64")
def decode_b64_payload(encoded: str):
    raw = base64.urlsafe_b64decode(encoded)
    obj = EnvelopeModel.model_validate_json(raw)
    return {"id": obj.id}""",
        'Base64-decodes input and parses it strictly as JSON via Pydantic model_validate_json (no pickle/marshal).',
    ),
    (
        """@router.post("/api/logs/compressed")
async def ingest_gzip_json(request: Request):
    raw = zlib.decompress(await request.body(), max_length=65536)
    items = json.loads(raw.decode("utf-8"))
    if not isinstance(items, list):
        raise HTTPException(400)
    return {"count": len(items)}""",
        'Caps zlib decompression length and parses payload with stdlib json.loads rather than pickle or marshal.',
    ),
]


# =============================================================================
# Standalone VULNERABLE endpoints for training balance (38 records)
# Balances the 38 hard-negative SAFE routes in train.jsonl (114 VULN / 114 SAFE)
# without altering the held-out valid.jsonl split.
# Extra weight on AUTHZ_IDOR (12) + 9 PATH_TRAVERSAL + 9 SSRF + 8 DESERIALIZATION.
# Each tuple: (vuln_code, vuln_class, vuln_trace, vuln_patch)
# =============================================================================
STANDALONE_VULNERABLE = [
    # --- AUTHZ / IDOR (12) ---
    (
        """@router.get("/api/tenants/{tenant_id}/billing")
def get_tenant_billing(tenant_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    info = db.scalar(select(BillingInfo).where(BillingInfo.tenant_id == tenant_id))
    if not info:
        raise HTTPException(404)
    return info""",
        'AUTHZ_IDOR',
        'Fetches BillingInfo by path parameter tenant_id without verifying user.tenant_id == tenant_id.',
        'if user.tenant_id != tenant_id: raise HTTPException(403)',
    ),
    (
        """@router.delete("/api/sessions/{session_id}")
def revoke_session(session_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sess = db.get(UserSession, session_id)
    if not sess:
        raise HTTPException(404)
    db.delete(sess)
    db.commit()
    return {"revoked": True}""",
        'AUTHZ_IDOR',
        'Deletes arbitrary UserSession by primary key without verifying sess.user_id == user.id.',
        'sess = db.scalar(select(UserSession).where(UserSession.id == session_id, UserSession.user_id == user.id))',
    ),
    (
        """@router.post("/api/orders/{order_id}/refund")
def refund_order(order_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    if not order:
        raise HTTPException(404)
    order.status = "refunded"
    db.commit()
    return {"order_id": order.id, "status": order.status}""",
        'AUTHZ_IDOR',
        'Allows any authenticated user to trigger a refund on arbitrary order_id without verifying order.customer_id == user.id or support_admin role.',
        "if order.customer_id != user.id and user.role != 'support_admin': raise HTTPException(403)",
    ),
    (
        """@router.patch("/api/cards/{card_id}/default")
def set_default_card(card_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    card = db.get(PaymentMethod, card_id)
    if not card:
        raise HTTPException(404)
    card.is_default = True
    db.commit()
    return {"card_id": card.id}""",
        'AUTHZ_IDOR',
        'Mutates PaymentMethod by card_id without checking card.owner_id == user.id.',
        'card = db.scalar(select(PaymentMethod).where(PaymentMethod.id == card_id, PaymentMethod.owner_id == user.id))',
    ),
    (
        """@router.get("/api/employees/{emp_id}/salary")
def read_salary(emp_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    emp = db.get(Employee, emp_id)
    if not emp:
        raise HTTPException(404)
    return {"employee_id": emp.id, "salary": emp.salary}""",
        'AUTHZ_IDOR',
        'Returns confidential Employee salary for arbitrary emp_id without checking user.id == emp_id or HR role.',
        "if user.id != emp_id and user.role != 'hr': raise HTTPException(403)",
    ),
    (
        """@router.put("/api/folders/{folder_id}/rename")
async def rename_folder(
    folder_id: int,
    body: RenameRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db),
):
    folder = await db.get(Folder, folder_id)
    if not folder:
        raise HTTPException(404)
    folder.name = body.name
    await db.commit()
    return folder""",
        'AUTHZ_IDOR',
        'Fetches and renames Folder by folder_id without verifying folder.owner_id == user.id.',
        'folder = await db.scalar(select(Folder).where(Folder.id == folder_id, Folder.owner_id == user.id))',
    ),
    (
        """@router.post("/api/teams/{team_id}/invite")
def invite_member(team_id: int, body: InviteIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    inv = TeamInvite(team_id=team_id, email=body.email, invited_by=user.id)
    db.add(inv)
    db.commit()
    return {"invited": body.email}""",
        'AUTHZ_IDOR',
        'Creates TeamInvite for arbitrary team_id without verifying that caller is an admin member of team_id.',
        "Verify TeamMember(team_id=team_id, user_id=user.id, role='admin') before adding TeamInvite.",
    ),
    (
        """@router.get("/api/tickets/{ticket_id}/messages")
def get_ticket_thread(ticket_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    msgs = db.scalars(select(TicketMessage).where(TicketMessage.ticket_id == ticket_id)).all()
    return msgs""",
        'AUTHZ_IDOR',
        'Exposes support ticket messages by ticket_id without checking ticket.requester_id == user.id or support agent privilege.',
        "Verify Ticket(id=ticket_id, requester_id=user.id) or user.role == 'support' before querying messages.",
    ),
    (
        """@router.post("/api/password-reset/force")
def force_password_reset(body: ForceResetIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    target = db.get(User, body.target_user_id)
    if not target:
        raise HTTPException(404)
    target.must_reset_password = True
    db.commit()
    return {"reset_required": True}""",
        'AUTHZ_IDOR',
        'Allows any authenticated user to force a password reset on arbitrary target_user_id without enforcing admin role.',
        "if user.role != 'admin': raise HTTPException(403)",
    ),
    (
        """@router.get("/api/exports/{export_uuid}/file")
def download_export_job(export_uuid: UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = db.scalar(select(ExportJob).where(ExportJob.uuid == export_uuid))
    if not job:
        raise HTTPException(404)
    return FileResponse(job.file_path)""",
        'AUTHZ_IDOR',
        'Serves private ExportJob file by UUID without checking job.created_by == user.id; UUIDs are not authorization.',
        'job = db.scalar(select(ExportJob).where(ExportJob.uuid == export_uuid, ExportJob.created_by == user.id))',
    ),
    (
        """@router.patch("/api/subscriptions/plan")
def change_org_plan(body: PlanChangeIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sub = db.scalar(select(OrgSubscription).where(OrgSubscription.org_id == body.org_id))
    if not sub:
        raise HTTPException(404)
    sub.tier = body.tier
    db.commit()
    return {"tier": sub.tier}""",
        'AUTHZ_IDOR',
        'Trusts client-supplied body.org_id without verifying user.org_id == body.org_id and admin role.',
        "if user.role != 'admin' or body.org_id != user.org_id: raise HTTPException(403)",
    ),
    (
        """@router.delete("/api/ssh-keys/{key_id}")
async def delete_ssh_key(key_id: int, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_async_db)):
    await db.execute(delete(SshKey).where(SshKey.id == key_id))
    await db.commit()
    return {"deleted": key_id}""",
        'AUTHZ_IDOR',
        'Deletes SshKey solely by primary key without scoping to SshKey.user_id == user.id.',
        'res = await db.execute(delete(SshKey).where(SshKey.id == key_id, SshKey.user_id == user.id))',
    ),
    # --- PATH TRAVERSAL (9) ---
    (
        """BACKUP_DIR = Path("/var/backups/app")

@router.get("/api/backups/{backup_name:path}")
def download_backup(backup_name: str, _: User = Depends(require_admin)):
    return FileResponse(BACKUP_DIR / backup_name)""",
        'PATH_TRAVERSAL',
        'Joins untrusted backup_name with BACKUP_DIR without .resolve() and .is_relative_to() containment validation.',
        'target = (BACKUP_DIR / backup_name).resolve()\nif not target.is_relative_to(BACKUP_DIR.resolve()): raise HTTPException(400)',
    ),
    (
        """TPL_DIR = "/srv/email_templates"

@router.post("/api/templates/write")
def write_template(body: TemplateWriteIn):
    dest = os.path.join(TPL_DIR, body.name)
    with open(dest, "w", encoding="utf-8") as f:
        f.write(body.content)
    return {"written": body.name}""",
        'PATH_TRAVERSAL',
        "Writes attacker-controlled content to os.path.join(TPL_DIR, body.name), allowing arbitrary file overwrite via '../' or leading '/'.",
        'dest = (Path(TPL_DIR) / body.name).resolve()\nif not dest.is_relative_to(Path(TPL_DIR).resolve()): raise HTTPException(400)',
    ),
    (
        """REPORT_ROOT = "/data/csv_reports"

@router.get("/api/reports/csv")
def read_csv_report(report_path: str):
    with open(f"{REPORT_ROOT}/{report_path}", "r", encoding="utf-8") as f:
        return PlainTextResponse(f.read(), media_type="text/csv")""",
        'PATH_TRAVERSAL',
        "Interpolates untrusted report_path into f-string path before open(), allowing '../' traversal outside REPORT_ROOT.",
        'target = (Path(REPORT_ROOT) / report_path).resolve()\nif not target.is_relative_to(Path(REPORT_ROOT).resolve()): raise HTTPException(400)',
    ),
    (
        """IMPORT_DIR = Path("/var/app/zip_imports")

@router.post("/api/import/zip")
def import_zip(upload: UploadFile):
    with zipfile.ZipFile(upload.file) as zf:
        zf.extractall(IMPORT_DIR)
    return {"imported": True}""",
        'PATH_TRAVERSAL',
        'zipfile.extractall() extracts untrusted archive entries without validating resolved destinations, enabling Zip Slip.',
        'Check (IMPORT_DIR.resolve() / m.filename).resolve().is_relative_to(IMPORT_DIR.resolve()) for every member before extracting.',
    ),
    (
        """ARTIFACTS_DIR = Path("/srv/ci/artifacts")

@router.get("/api/artifacts/{build_id}/{file_name:path}")
def get_build_artifact(build_id: str, file_name: str):
    artifact = ARTIFACTS_DIR / build_id / file_name
    return FileResponse(artifact)""",
        'PATH_TRAVERSAL',
        'Constructs path from untrusted build_id and file_name without .resolve() and is_relative_to(ARTIFACTS_DIR) check.',
        'artifact = (ARTIFACTS_DIR / build_id / file_name).resolve()\nif not artifact.is_relative_to(ARTIFACTS_DIR.resolve()): raise HTTPException(400)',
    ),
    (
        """CACHE_ROOT = Path("/var/cache/service")

@router.delete("/api/cache/file")
def purge_cache_file(filename: str):
    (CACHE_ROOT / filename).unlink()
    return {"purged": filename}""",
        'PATH_TRAVERSAL',
        'Unlinks untrusted CACHE_ROOT / filename without canonical containment validation, allowing arbitrary file deletion.',
        'target = (CACHE_ROOT / filename).resolve()\nif not target.is_relative_to(CACHE_ROOT.resolve()): raise HTTPException(400)',
    ),
    (
        """HELP_DIR = Path("/opt/app/help")

@router.get("/api/help/{topic:path}")
def read_help_topic(topic: str):
    if topic.startswith(".."):
        raise HTTPException(400)
    return PlainTextResponse((HELP_DIR / topic).read_text())""",
        'PATH_TRAVERSAL',
        "Checking only topic.startswith('..') is bypassed by nested 'sub/../../etc/passwd' or absolute path '/etc/passwd'.",
        'target = (HELP_DIR / topic).resolve()\nif not target.is_relative_to(HELP_DIR.resolve()): raise HTTPException(400)',
    ),
    (
        """PKG_DIR = Path("/var/app/packages")

@router.post("/api/packages/unpack")
def unpack_package(pkg: UploadFile):
    with tarfile.open(fileobj=pkg.file, mode="r:*") as tf:
        tf.extractall(PKG_DIR)
    return {"unpacked": True}""",
        'PATH_TRAVERSAL',
        "tarfile.extractall() without filter='data' allows Tar Slip and symlink escapes outside PKG_DIR.",
        "tf.extractall(PKG_DIR.resolve(), filter='data')",
    ),
    (
        """PUBLIC_DIR = "/srv/public_assets"

@router.get("/api/static-read")
async def read_static_asset(rel: str):
    async with aiofiles.open(os.path.join(PUBLIC_DIR, rel), "rb") as f:
        return Response(content=await f.read())""",
        'PATH_TRAVERSAL',
        'Passes os.path.join(PUBLIC_DIR, rel) directly to aiofiles.open without canonical containment check.',
        'target = (Path(PUBLIC_DIR) / rel).resolve()\nif not target.is_relative_to(Path(PUBLIC_DIR).resolve()): raise HTTPException(400)',
    ),
    # --- SSRF (9) ---
    (
        """@router.post("/api/link-preview")
async def preview_link(body: LinkPreviewIn):
    async with httpx.AsyncClient(timeout=5) as client:
        r = await client.get(body.url)
    return {"title_len": len(r.text)}""",
        'SSRF',
        'Fetches arbitrary user-supplied body.url with httpx without host allowlist, DNS IP validation, or disabling redirects.',
        'Enforce https scheme, verify ip.is_global for all resolved DNS addresses, and set follow_redirects=False.',
    ),
    (
        """@router.get("/api/proxy/image")
def proxy_image(img_url: str):
    resp = requests.get(img_url, timeout=5)
    return Response(content=resp.content, media_type="image/png")""",
        'SSRF',
        'Passes arbitrary img_url query parameter directly to requests.get(), exposing internal services and metadata endpoints.',
        'Validate https scheme, verify ip.is_global for resolved IPs, and set allow_redirects=False.',
    ),
    (
        """@router.post("/api/alerts/test-url")
async def test_alert_url(url: str):
    if not url.startswith("https://hooks.company.com"):
        raise HTTPException(400)
    async with httpx.AsyncClient() as client:
        r = await client.post(url, json={"test": True})
    return {"status": r.status_code}""",
        'SSRF',
        "Prefix check url.startswith('https://hooks.company.com') is bypassed by 'https://hooks.company.com.evil.tld'.",
        "parsed = urllib.parse.urlsplit(url); require parsed.scheme == 'https' and parsed.hostname == 'hooks.company.com' with follow_redirects=False.",
    ),
    (
        """@router.post("/api/fetch-xml")
def fetch_xml_feed(feed_url: str):
    with urllib.request.urlopen(feed_url, timeout=5) as resp:
        return PlainTextResponse(resp.read().decode("utf-8"))""",
        'SSRF',
        'urllib.request.urlopen() accepts arbitrary schemes (including file://) and internal network destinations.',
        'Validate https scheme + DNS ip.is_global and use httpx.get(feed_url, follow_redirects=False).',
    ),
    (
        """@router.post("/api/crawler/check")
async def check_crawlable(target_url: str):
    async with aiohttp.ClientSession() as session:
        async with session.get(target_url) as resp:
            return {"status": resp.status}""",
        'SSRF',
        'Issues outbound aiohttp GET to untrusted target_url without scheme, IP, or redirect restrictions.',
        'Require https scheme, check ip.is_global on resolved addresses, and set allow_redirects=False.',
    ),
    (
        """@router.post("/api/pdf/from-html-url")
async def html_url_to_pdf(page_url: str):
    parsed = urllib.parse.urlsplit(page_url)
    if parsed.hostname == "localhost":
        raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        html = (await client.get(page_url)).text
    return {"chars": len(html)}""",
        'SSRF',
        "Blocking only 'localhost' misses 127.0.0.1, [::1], 169.254.169.254, and private subnets, and follow_redirects=True enables redirect SSRF.",
        'Enforce https, verify ip.is_global on all resolved IPs, and set follow_redirects=False.',
    ),
    (
        """@router.get("/api/health/upstream")
def check_upstream(host: str):
    r = requests.get(f"http://{host}/health", timeout=2)
    return {"status": r.status_code}""",
        'SSRF',
        'Interpolates user-supplied host into outbound HTTP request, permitting internal service probing and metadata access.',
        'Restrict host via a fixed server-side allowlist dictionary of permitted upstream URLs with allow_redirects=False.',
    ),
    (
        """@router.post("/api/webhooks/replay")
async def replay_webhook(url: str):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400)
    for info in socket.getaddrinfo(parsed.hostname, 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        r = await client.post(url, json={"replay": True})
    return {"status": r.status_code}""",
        'SSRF',
        'Validates initial DNS resolution but sets follow_redirects=True, allowing a 302 redirect to internal/metadata IPs.',
        'Change follow_redirects=True to follow_redirects=False.',
    ),
    (
        """@router.post("/api/schemas/validate-remote")
def fetch_remote_schema(schema_url: HttpUrl):
    r = requests.get(str(schema_url), timeout=5)
    return r.json()""",
        'SSRF',
        'Pydantic HttpUrl validates syntax only; requests.get allows internal IPs and follows redirects by default.',
        'Resolve schema_url.host, verify ip.is_global for all resolved IPs, and pass allow_redirects=False.',
    ),
    # --- DESERIALIZATION (8) ---
    (
        """@router.post("/api/models/load")
async def load_user_model(file: UploadFile):
    obj = pickle.loads(await file.read())
    return {"type": type(obj).__name__}""",
        'DESERIALIZATION',
        'Deserializes untrusted uploaded bytes with pickle.loads(), allowing arbitrary code execution.',
        'Replace pickle with JSON/safetensors/ONNX and validate with a strict Pydantic schema.',
    ),
    (
        """@router.post("/api/ci/parse-yaml")
async def parse_ci_yaml(request: Request):
    cfg = yaml.load(await request.body(), Loader=yaml.Loader)
    return {"jobs": list(cfg.keys())}""",
        'DESERIALIZATION',
        'yaml.load with yaml.Loader permits arbitrary Python object instantiation and RCE on untrusted YAML.',
        'cfg = yaml.safe_load(await request.body())',
    ),
    (
        """@router.post("/api/checkpoints/score")
async def score_checkpoint(file: UploadFile):
    raw = await file.read()
    ckpt = torch.load(io.BytesIO(raw), weights_only=False)
    return {"params": len(ckpt)}""",
        'DESERIALIZATION',
        'torch.load(..., weights_only=False) executes pickle opcodes embedded in untrusted checkpoint uploads.',
        'ckpt = torch.load(io.BytesIO(raw), weights_only=True)',
    ),
    (
        """@router.post("/api/embeddings/upload")
async def upload_embeddings(file: UploadFile):
    arr = np.load(io.BytesIO(await file.read()), allow_pickle=True)
    return {"dims": list(arr.shape)}""",
        'DESERIALIZATION',
        'np.load(..., allow_pickle=True) unpickles arbitrary Python objects from untrusted .npy uploads.',
        'arr = np.load(io.BytesIO(await file.read()), allow_pickle=False)',
    ),
    (
        """@router.post("/api/jobs/restore")
def restore_job(payload: str = Body(...)):
    job = jsonpickle.decode(payload)
    return {"restored": str(job)}""",
        'DESERIALIZATION',
        'jsonpickle.decode() instantiates arbitrary Python classes from untrusted JSON payloads, causing RCE.',
        'job = JobModel.model_validate_json(payload)',
    ),
    (
        """@router.post("/api/rules/eval-yaml")
def eval_rules_yaml(text: str = Body(..., media_type="text/plain")):
    parsed = yaml.unsafe_load(text)
    return {"rules": len(parsed)}""",
        'DESERIALIZATION',
        'yaml.unsafe_load() executes arbitrary Python constructors embedded in untrusted YAML input.',
        'parsed = yaml.safe_load(text)',
    ),
    (
        """@router.post("/api/sklearn/infer")
def infer_sklearn(model_upload: UploadFile, row: str = Form(...)):
    model = joblib.load(model_upload.file)
    return {"pred": model.predict([json.loads(row)]).tolist()}""",
        'DESERIALIZATION',
        'joblib.load() internally uses pickle on untrusted uploaded files, leading to immediate RCE.',
        'Do not load client-uploaded joblib/pickle models; select a pre-deployed server model by allowlisted ID.',
    ),
    (
        """@router.post("/api/closures/run")
def run_closure(encoded: str = Body(...)):
    func = dill.loads(base64.b64decode(encoded))
    return {"output": func()}""",
        'DESERIALIZATION',
        'dill.loads() deserializes and executes arbitrary pickled Python callables from untrusted input.',
        'Accept a Pydantic model with Literal operation names instead of serialized closures.',
    ),
]


def make_record(
    code: str,
    status: str,
    vuln_class: str,
    trace: str,
    patch: str,
    schema: str = 'trace-first',
) -> dict:
    user_msg = f'Audit this FastAPI endpoint for security vulnerabilities:\n\n```python\n{code}\n```'
    if schema == 'trace-first':
        system_prompt = SYSTEM_PROMPT_TRACE_FIRST
        assistant_msg = f'TRACE: {trace}\nSTATUS: {status}\nCLASS: {vuln_class}\nPATCH: {patch}'
    else:
        system_prompt = SYSTEM_PROMPT_STATUS_FIRST
        assistant_msg = f'STATUS: {status}\nCLASS: {vuln_class}\nTRACE: {trace}\nPATCH: {patch}'
    return {
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_msg},
            {'role': 'assistant', 'content': assistant_msg},
        ]
    }


def summarize_split(name: str, rows: list[dict]) -> str:
    statuses, classes = Counter(), Counter()
    for r in rows:
        for line in r['messages'][2]['content'].splitlines():
            if line.startswith('STATUS: '):
                statuses[line.split(': ', 1)[1]] += 1
            elif line.startswith('CLASS: '):
                classes[line.split(': ', 1)[1]] += 1
    return f'{name:11s}: {len(rows):3d} rows | status={dict(statuses)} | class={dict(classes)}'


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build leak-free, stratified train/valid JSONL splits for FastAPI security LoRA'
    )
    parser.add_argument('--out-dir', type=Path, default=Path('data'), help='Output directory for JSONL splits')
    parser.add_argument('--seed', type=int, default=42, help='PRNG seed for deterministic splitting')
    parser.add_argument(
        '--schema',
        choices=['trace-first', 'status-first'],
        default='trace-first',
        help="Assistant output ordering ('trace-first' reasons in TRACE before predicting STATUS)",
    )
    parser.add_argument(
        '--val-pairs-per-class',
        type=int,
        default=5,
        help='Number of contrastive pairs per vulnerability class held out for valid.jsonl',
    )
    parser.add_argument(
        '--val-hard-negatives',
        type=int,
        default=10,
        help='Number of standalone hard-negative SAFE routes held out for valid.jsonl',
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Group contrastive pairs by vulnerability class so train/valid have ZERO pair leakage
    # and every vulnerability class is evenly represented in valid.jsonl.
    pairs_by_class: dict[str, list[tuple]] = defaultdict(list)
    for pair in PAIRS:
        pairs_by_class[pair[1]].append(pair)

    train_records: list[dict] = []
    valid_records: list[dict] = []

    for v_class in sorted(pairs_by_class.keys()):
        class_pairs = list(pairs_by_class[v_class])
        if args.val_pairs_per_class >= len(class_pairs):
            raise ValueError(
                f'val_pairs_per_class ({args.val_pairs_per_class}) must be < {len(class_pairs)} for {v_class}'
            )
        rng.shuffle(class_pairs)
        val_pairs = class_pairs[: args.val_pairs_per_class]
        trn_pairs = class_pairs[args.val_pairs_per_class :]

        for v_code, cls, v_trace, v_patch, s_code, s_trace in trn_pairs:
            train_records.append(make_record(v_code, 'VULNERABLE', cls, v_trace, v_patch, args.schema))
            train_records.append(make_record(s_code, 'SAFE', 'NONE', s_trace, 'No change required.', args.schema))

        for v_code, cls, v_trace, v_patch, s_code, s_trace in val_pairs:
            valid_records.append(make_record(v_code, 'VULNERABLE', cls, v_trace, v_patch, args.schema))
            valid_records.append(make_record(s_code, 'SAFE', 'NONE', s_trace, 'No change required.', args.schema))

    # Split standalone hard-negative SAFE endpoints cleanly between train and valid
    hard_negs = list(HARD_NEGATIVE_SAFE)
    if args.val_hard_negatives >= len(hard_negs):
        raise ValueError(f'val_hard_negatives ({args.val_hard_negatives}) must be < {len(hard_negs)}')
    rng.shuffle(hard_negs)
    for s_code, s_trace in hard_negs[: args.val_hard_negatives]:
        valid_records.append(make_record(s_code, 'SAFE', 'NONE', s_trace, 'No change required.', args.schema))
    for s_code, s_trace in hard_negs[args.val_hard_negatives :]:
        train_records.append(make_record(s_code, 'SAFE', 'NONE', s_trace, 'No change required.', args.schema))

    # Add standalone VULNERABLE routes to train_records only, balancing the extra
    # hard-negative SAFE routes (exact 50/50 train split) while leaving valid.jsonl unchanged.
    for v_code, cls, v_trace, v_patch in STANDALONE_VULNERABLE:
        train_records.append(make_record(v_code, 'VULNERABLE', cls, v_trace, v_patch, args.schema))

    rng.shuffle(valid_records)
    rng.shuffle(train_records)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / 'train.jsonl', 'w', encoding='utf-8') as f:
        for row in train_records:
            f.write(json.dumps(row) + '\n')

    with open(args.out_dir / 'valid.jsonl', 'w', encoding='utf-8') as f:
        for row in valid_records:
            f.write(json.dumps(row) + '\n')

    print(f'Wrote splits to {args.out_dir}/ (schema={args.schema}, pair-grouped, zero leakage, seed={args.seed})')
    print(' ', summarize_split('train.jsonl', train_records))
    print(' ', summarize_split('valid.jsonl', valid_records))


if __name__ == '__main__':
    main()
