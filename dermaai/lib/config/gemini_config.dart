/// إعدادات Gemini للشات بوت.
///
/// طريقة الحصول على مفتاح مجاني:
/// 1) افتح https://aistudio.google.com/apikey
/// 2) سجّل دخول بحساب Google واضغط "Create API key"
/// 3) الصق المفتاح مكان الفراغ تحت بين علامتي التنصيص
///
/// بديل: شغّل التطبيق بـ
/// flutter run --dart-define=GEMINI_API_KEY=YOUR_KEY
class GeminiConfig {
  GeminiConfig._();

  static const String apiKey = String.fromEnvironment(
    'GEMINI_API_KEY',
    defaultValue: '',
  );

  /// موديل سريع ومجاني ضمن الطبقة المجانية
  static const String model = 'gemini-2.5-flash';

  static bool get isConfigured => apiKey.trim().isNotEmpty;
}
