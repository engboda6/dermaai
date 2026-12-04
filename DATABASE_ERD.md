# DermaAI — Firebase (Cloud Firestore) Database ERD

This document describes the Cloud Firestore data model used by the **DermaAI** Flutter application, derived directly from `dermaai/lib/services/auth_service.dart` and `dermaai/lib/services/firestore_service.dart`.

![DermaAI Firestore ERD](docs/database_erd.png)

## Entity-Relationship Diagram (Mermaid)

```mermaid
erDiagram
    USERS ||--o{ ANALYSES : "performs (1:N)"
    USERS ||--o{ REMINDERS : "schedules (1:N)"

    USERS {
        string userId PK "Firebase Auth UID (Document ID)"
        string name "User display name"
        string email "User email address"
        string language "Preferred UI language ('ar' default)"
        timestamp createdAt "Server timestamp at registration"
    }

    ANALYSES {
        string analysisId PK "Auto-generated Firestore Document ID"
        string userId FK "References USERS.userId"
        string imageUrl "Cloudinary secure image URL"
        array topPredictions "List of {disease: string, confidence: double}"
        string severity "Risk level ('High', 'Moderate', 'Mild')"
        timestamp createdAt "Server timestamp of scan"
    }

    REMINDERS {
        string reminderId PK "Auto-generated Firestore Document ID"
        string userId FK "References USERS.userId"
        string title "Reminder title / description"
        timestamp scheduledAt "Scheduled notification date & time"
        string status "State (e.g. 'scheduled')"
    }
```

## Collections & Schema Details

### 1. `users`
- **Document ID:** `userId` (matches Firebase Authentication `uid`)
- **Created in:** `AuthService.register()`
- **Fields:**
  - `name` (`string`): User full name.
  - `email` (`string`): Registered email address.
  - `language` (`string`): Preferred language code (defaults to `'ar'`).
  - `createdAt` (`timestamp`): `FieldValue.serverTimestamp()`.

### 2. `analyses`
- **Document ID:** Auto-generated `analysisId`
- **Created in:** `FirestoreService.saveAnalysis()`
- **Fields:**
  - `userId` (`string`, FK -> `users.userId`): Owner of the skin scan.
  - `imageUrl` (`string`): Uploaded lesion image URL (hosted on Cloudinary).
  - `topPredictions` (`array<map>`): Top-3 model predictions, each containing `disease` (`string`) and `confidence` (`number`).
  - `severity` (`string`): Computed clinical risk tier (`'High'`, `'Moderate'`, or `'Mild'`).
  - `createdAt` (`timestamp`): `FieldValue.serverTimestamp()`.

### 3. `reminders`
- **Document ID:** Auto-generated `reminderId`
- **Created in:** `FirestoreService.addReminder()` / `addReminderAndGetRef()`
- **Fields:**
  - `userId` (`string`, FK -> `users.userId`): Owner of the reminder.
  - `title` (`string`): Reminder text.
  - `scheduledAt` (`timestamp`): Target notification timestamp.
  - `status` (`string`): Current reminder state (`'scheduled'`, updated via `updateReminderStatus()`).

## Relationships
- **USERS (1) ──< (N) ANALYSES:** One user can perform many skin lesion analyses, queried via `.where('userId', isEqualTo: userId).orderBy('createdAt', descending: true)`.
- **USERS (1) ──< (N) REMINDERS:** One user can schedule many follow-up reminders, queried via `.where('userId', isEqualTo: userId).orderBy('scheduledAt')`.
