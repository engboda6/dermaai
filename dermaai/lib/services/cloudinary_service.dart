import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

/// خدمة مسؤولة بس عن رفع صور الفحص إلى Cloudinary
/// وإرجاع رابط دائم نقدر نخزنه بـ Firestore.
class CloudinaryService {
  // بدّل هاد باسم الـ Cloud Name تبعك (يلي شفناه بـ API Keys)
  static const String cloudName = 'ddgfxttc';

  // اسم الـ Upload Preset يلي عملناه (لازم يكون Unsigned)
  static const String uploadPreset = 'dermaai_scans';

  /// رابط الرفع الرسمي تبع Cloudinary لهاد الـ Cloud Name بالتحديد
  static Uri get _uploadUrl => Uri.parse(
    'https://api.cloudinary.com/v1_1/$cloudName/image/upload',
  );

  /// بيرفع ملف صورة ويرجع رابط الصورة (URL) بعد نجاح الرفع.
  /// بيرمي Exception لو صار خطأ (مشكلة إنترنت، أو رد غير متوقع من Cloudinary).
  static Future<String> uploadImage(File imageFile) async {
    // multipart request لأنه عم نرفع ملف (مش نص عادي)
    final request = http.MultipartRequest('POST', _uploadUrl);

    // اسم الـ preset لازم يترسل كـ form field عادي
    request.fields['upload_preset'] = uploadPreset;

    // إضافة الملف نفسه للطلب
    request.files.add(
      await http.MultipartFile.fromPath('file', imageFile.path),
    );

    // إرسال الطلب واستقبال الرد
    final streamedResponse = await request.send();
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode != 200) {
      throw Exception('فشل رفع الصورة: ${response.body}');
    }

    // Cloudinary بيرجع JSON فيه حقل secure_url هو رابط الصورة النهائي
    final data = jsonDecode(response.body) as Map<String, dynamic>;
    return data['secure_url'] as String;
  }
}