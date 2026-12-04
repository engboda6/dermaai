import 'dart:io';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'package:flutter_litert/flutter_litert.dart';

const List<String> kClassNames = [
  "Actinic Keratosis",
  "Basal Cell Carcinoma",
  "Benign Keratosis",
  "Dermatofibroma",
  "Melanocytic Nevus",
  "Melanoma",
  "Vascular Lesion",
];

const int kImageSize = 224; // حجم الموديل الرئيسي
const int kSkinDetectorImageSize = 160; // حجم موديل التصفية

// الحد الأدنى لاعتبار الصورة "جلد" — أي رقم أقل من هيك بنعتبرها مش جلد
const double kSkinConfidenceThreshold = 0.6;
const double kDiseaseConfidenceThreshold = 0.45;

class ModelService {
  Interpreter? _interpreter;
  Interpreter? _skinDetectorInterpreter;

  /// تحميل الموديلين الاثنين — استدعيها مرة وحدة بس عند فتح التطبيق
  Future<void> loadModel() async {
    _interpreter = await Interpreter.fromAsset(
      'assets/model/efficientnet_b0_dermaai.tflite',
    );
    _skinDetectorInterpreter = await Interpreter.fromAsset(
      'assets/model/skin_detector.tflite',
    );
  }

  /// تجهيز صورة بأي حجم مطلوب (بنستخدمها للموديلين الاثنين بأحجام مختلفة)
  Float32List _preprocessImage(
      File imageFile,
      int targetSize, {
        required bool normalize,
      }) {
    final rawImage = img.decodeImage(imageFile.readAsBytesSync())!;
    final resized = img.copyResize(
      rawImage,
      width: targetSize,
      height: targetSize,
    );

    final buffer = Float32List(1 * targetSize * targetSize * 3);
    int index = 0;
    for (int y = 0; y < targetSize; y++) {
      for (int x = 0; x < targetSize; x++) {
        final pixel = resized.getPixel(x, y);
        if (normalize) {
          // موديل التصفية (skin detector) اتدرّب على قيم 0-1
          buffer[index++] = pixel.r / 255.0;
          buffer[index++] = pixel.g / 255.0;
          buffer[index++] = pixel.b / 255.0;
        } else {
          // الموديل الرئيسي (EfficientNet-B0) عنده تطبيع داخلي —
          // بيتوقع قيم البكسل الخام 0-255 بدون قسمة
          buffer[index++] = pixel.r.toDouble();
          buffer[index++] = pixel.g.toDouble();
          buffer[index++] = pixel.b.toDouble();
        }
      }
    }
    return buffer;
  }

  /// تشغيل موديل التصفية — بيرجع نسبة احتمال إنها "جلد" (0 إلى 1)
  double _predictSkinConfidence(File imageFile) {
    if (_skinDetectorInterpreter == null) {
      throw Exception('موديل التصفية لسا ما انحمّل');
    }

    final input = _preprocessImage(
      imageFile,
      kSkinDetectorImageSize,
      normalize: true, // موديل التصفية بيحتاج قيم 0-1
    ).reshape([1, kSkinDetectorImageSize, kSkinDetectorImageSize, 3]);

    // مخرج واحد بس (تصنيف ثنائي) — قيمة واحدة بين 0 و1
    final output = List.filled(1, 0.0).reshape([1, 1]);

    _skinDetectorInterpreter!.run(input, output);

    // تذكر: بالتدريب كان الترتيب not_skin=0, skin=1
    // يعني القيمة يلي رجعت هي مباشرة احتمال "skin"
    return output[0][0] as double;
  }

  /// تشغيل الموديل الرئيسي (8 فئات) على الصورة
  Map<String, dynamic> _predictDisease(File imageFile) {
    final input = _preprocessImage(
      imageFile,
      kImageSize,
      normalize: false, // EfficientNet-B0 عنده تطبيع داخلي، بدون قسمة يدوية
    ).reshape([1, kImageSize, kImageSize, 3]);

    final output = List.filled(
      1 * kClassNames.length,
      0.0,
    ).reshape([1, kClassNames.length]);

    _interpreter!.run(input, output);

    final probabilities = List<double>.from(output[0]);

    final indexed = List.generate(
      probabilities.length,
          (i) => MapEntry(i, probabilities[i]),
    )..sort((a, b) => b.value.compareTo(a.value));

    final top3 = indexed.take(3).map((entry) {
      return {
        'disease': kClassNames[entry.key],
        'confidence': double.parse(entry.value.toStringAsFixed(4)),
      };
    }).toList();

    const highRiskClasses = {
      'Melanoma',
      'Basal Cell Carcinoma',
    };
    final topDisease = top3[0]['disease'] as String;
    final topConfidence = top3[0]['confidence'] as double;

    String severity;
    if (highRiskClasses.contains(topDisease) && topConfidence > 0.7) {
      severity = 'High';
    } else if (topConfidence > 0.5) {
      severity = 'Moderate';
    } else {
      severity = 'Mild';
    }

    final isConfident = topConfidence >= kDiseaseConfidenceThreshold;

    return {
      'top_predictions': top3,
      'severity': severity,
      'is_confident': isConfident,
    };
  }

  /// نقطة الدخول الرئيسية — هاي يلي رح تنادي الشاشة عليها.
  /// أول شي بتفحص إذا الصورة أصلاً جلد، ولو لأ بترجع نتيجة مختلفة.
  Map<String, dynamic> predict(File imageFile) {
    if (_interpreter == null || _skinDetectorInterpreter == null) {
      throw Exception('الموديلات لسا ما انحملوا — نادي loadModel() أول');
    }

    final skinConfidence = _predictSkinConfidence(imageFile);

    if (skinConfidence < kSkinConfidenceThreshold) {
      // الصورة مش جلد أصلاً — نوقف هون ونرجع نتيجة خاصة
      return {
        'is_skin': false,
        'skin_confidence': double.parse(skinConfidence.toStringAsFixed(4)),
      };
    }

    // الصورة جلد فعلاً — نكمل عالموديل الرئيسي
    final diseaseResult = _predictDisease(imageFile);
    return {
      'is_skin': true,
      'skin_confidence': double.parse(skinConfidence.toStringAsFixed(4)),
      ...diseaseResult,
    };
  }

  void dispose() {
    _interpreter?.close();
    _skinDetectorInterpreter?.close();
  }
}