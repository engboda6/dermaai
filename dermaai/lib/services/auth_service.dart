import 'package:firebase_auth/firebase_auth.dart';
import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:flutter/foundation.dart';

/// كل عمليات تسجيل الدخول/الخروج/إنشاء الحساب بتمر من هون.
/// لما مستخدم يسجّل حساب جديد، بنعمله كمان مستند بـ Firestore تحت users/{uid}.
class AuthService extends ChangeNotifier {
  final FirebaseAuth _auth = FirebaseAuth.instance;
  final FirebaseFirestore _db = FirebaseFirestore.instance;

  Stream<User?> get authStateChanges => _auth.authStateChanges();
  User? get currentUser => _auth.currentUser;

  /// تسجيل حساب جديد بالإيميل والباسورد
  Future<void> register({
    required String name,
    required String email,
    required String password,
  }) async {
    final credential = await _auth.createUserWithEmailAndPassword(
      email: email,
      password: password,
    );

    final uid = credential.user!.uid;

    // إنشاء مستند المستخدم بـ Firestore
    await _db.collection('users').doc(uid).set({
      'name': name,
      'email': email,
      'createdAt': FieldValue.serverTimestamp(),
      'language': 'ar',
    });

    await credential.user!.updateDisplayName(name);
    notifyListeners();
  }

  /// تسجيل الدخول بالإيميل والباسورد
  Future<void> login({
    required String email,
    required String password,
  }) async {
    await _auth.signInWithEmailAndPassword(email: email, password: password);
    notifyListeners();
  }

  /// تسجيل الخروج
  Future<void> logout() async {
    await _auth.signOut();
    notifyListeners();
  }

  /// إعادة تعيين كلمة السر
  Future<void> sendPasswordReset(String email) async {
    await _auth.sendPasswordResetEmail(email: email);
  }

  /// جلب الـ ID Token — بنبعته مع كل طلب لـ FastAPI backend
  /// عشان الـ backend يتحقق إنه المستخدم فعلاً مسجّل دخول
  Future<String?> getIdToken() async {
    return await _auth.currentUser?.getIdToken();
  }
}