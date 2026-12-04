import 'package:cloud_firestore/cloud_firestore.dart';

/// كل عمليات القراءة والكتابة على Firestore.
class FirestoreService {
  final FirebaseFirestore _db = FirebaseFirestore.instance;

  // ---------- المستخدم (User Profile) ----------

  Future<DocumentSnapshot> getUserProfile(String userId) {
    return _db.collection('users').doc(userId).get();
  }

  Future<void> updateLanguage(String userId, String language) async {
    await _db.collection('users').doc(userId).update({
      'language': language,
    });
  }

  // ---------- التحليلات (Analyses) ----------

  /// حفظ نتيجة تحليل جديدة (رابط الصورة من Cloudinary + بيانات النتيجة)
  Future<void> saveAnalysis({
    required String userId,
    required String imageUrl,
    required List<Map<String, dynamic>> topPredictions,
    required String severity,
  }) async {
    await _db.collection('analyses').add({
      'userId': userId,
      'imageUrl': imageUrl,
      'topPredictions': topPredictions, // [{disease: "...", confidence: 0.94}, ...]
      'severity': severity,
      'createdAt': FieldValue.serverTimestamp(),
    });
  }

  /// جلب سجل التحليلات لمستخدم معيّن (History screen)
  Stream<QuerySnapshot> getUserAnalyses(String userId) {
    return _db
        .collection('analyses')
        .where('userId', isEqualTo: userId)
        .orderBy('createdAt', descending: true)
        .snapshots();
  }

  // ---------- التذكيرات (Reminders) ----------

  Future<void> addReminder({
    required String userId,
    required String title,
    required DateTime scheduledAt,
  }) async {
    await _db.collection('reminders').add({
      'userId': userId,
      'title': title,
      'scheduledAt': Timestamp.fromDate(scheduledAt),
      'status': 'scheduled',
    });
  }

  Future<DocumentReference> addReminderAndGetRef({
    required String userId,
    required String title,
    required DateTime scheduledAt,
  }) async {
    return await _db.collection('reminders').add({
      'userId': userId,
      'title': title,
      'scheduledAt': Timestamp.fromDate(scheduledAt),
      'status': 'scheduled',
    });
  }

  Stream<QuerySnapshot> getUserReminders(String userId) {
    return _db
        .collection('reminders')
        .where('userId', isEqualTo: userId)
        .orderBy('scheduledAt')
        .snapshots();
  }

  Future<void> updateReminderStatus(String reminderId, String status) async {
    await _db.collection('reminders').doc(reminderId).update({
      'status': status,
    });
  }
}