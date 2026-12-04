import 'package:flutter/material.dart';

class AppColors {
  AppColors._();

  // ألوان الثيم المستوحاة من الصورة المرجعية (Sage / Olive)
  static const Color primary = Color(0xFF6C7854);
  static const Color primaryDark = Color(0xFF505A42);
  static const Color secondary = Color(0xFF8C9A7C);
  static const Color sageTint = Color(0xFFEDF0E7);

  // خلفيات وأسطح
  static const Color background = Color(0xFFFFFFFF);
  static const Color surface = Color(0xFFFFFFFF);
  static const Color surfaceMuted = Color(0xFFF0F0F0);
  static const Color surfaceAlt = Color(0xFFEEEFF0);

  // نصوص
  static const Color textPrimary = Color(0xFF2C302A);
  static const Color textSecondary = Color(0xFF555B50);
  static const Color muted = Color(0xFF8A8F85);

  // حدود
  static const Color border = Color(0xFFE7E7E7);
  static const Color outline = Color(0xFFD3D3D3);

  // ألوان الحالات
  static const Color danger = Color(0xFFB3403A);
  static const Color warning = Color(0xFFA96D15);
  static const Color success = Color(0xFF3F7A45);

  static const LinearGradient primaryGradient = LinearGradient(
    colors: [primary, primary],
    begin: Alignment.centerLeft,
    end: Alignment.centerRight,
  );
}
