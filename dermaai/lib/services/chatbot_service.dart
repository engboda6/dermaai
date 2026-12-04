import 'dart:convert';

import 'package:http/http.dart' as http;

import '../config/gemini_config.dart';

/// شاتبوت DermaAI:
/// - لو مفتاح Gemini مضبوط، بيجاوب من الـ API (مع تاريخ المحادثة).
/// - لو لا، بيرجع للأسئلة الجاهزة المحلية كخطة احتياطية.
class SuggestedQuestion {
  final String question;
  final String answer;

  SuggestedQuestion({required this.question, required this.answer});
}

class ChatbotService {
  /// الأسئلة الجاهزة — وحدة لكل مرض من الثمانية
  static final List<SuggestedQuestion> suggestedQuestions = [
    SuggestedQuestion(
      question: 'ما هو الميلانوما (Melanoma)؟',
      answer:
      '**التعريف**\nالميلانوما هو أخطر أنواع سرطان الجلد، وبينشأ من '
          'خلايا الميلانين المسؤولة عن لون البشرة.\n\n'
          '**الأعراض**\nشامة بتتغيّر بشكلها أو لونها أو حجمها بسرعة، حواف '
          'غير منتظمة، ألوان متعددة بنفس البقعة، أو نزيف وحكة غير مبررة.\n\n'
          '**الأسباب**\nالتعرض المفرط لأشعة الشمس فوق البنفسجية (خصوصاً '
          'الحروق الشمسية بمرحلة الطفولة)، البشرة الفاتحة، وجود شامات '
          'كتيرة، أو تاريخ عائلي بالمرض.\n\n'
          '**الوقاية**\nاستخدام واقي شمس بانتظام، تجنّب أسرّة التسمير '
          '(tanning beds)، والفحص الذاتي الدوري للشامات (تغيّر بالشكل، '
          'اللون، أو الحجم يستدعي مراجعة طبيب فوراً).',
    ),
    SuggestedQuestion(
      question: 'ما هي الوحمة الميلانينية (Melanocytic Nevus)؟',
      answer:
      '**التعريف**\nشامة حميدة شائعة جداً، ومعظم الناس عندهم عدة '
          'شامات بجسمهم بشكل طبيعي منذ الطفولة أو تظهر بالمراهقة.\n\n'
          '**الأعراض**\nبقعة بنية أو سوداء صغيرة، ملساء أو بارزة قليلاً، '
          'بحواف منتظمة ولون موحّد.\n\n'
          '**الأسباب**\nتجمّع طبيعي لخلايا الميلانين، وممكن يزيد عددها مع '
          'التعرض للشمس أو التغيرات الهرمونية.\n\n'
          '**الوقاية**\nمش محتاجة وقاية خاصة لأنها حميدة، بس مهم المتابعة '
          'الدورية ومراجعة طبيب لو لاحظت أي تغيّر مفاجئ بشكلها أو حجمها.',
    ),
    SuggestedQuestion(
      question: 'ما هو سرطان الخلايا القاعدية (Basal Cell Carcinoma)؟',
      answer:
      '**التعريف**\nأشيع نوع سرطان جلد على الإطلاق، وعادة بينمو ببطء '
          'ونادراً ما ينتشر لأماكن تانية بالجسم.\n\n'
          '**الأعراض**\nنتوء لامع شفاف أو وردي، أحياناً فيه أوعية دموية '
          'ظاهرة، أو جرح ما بيلتئم وبينزف بسهولة.\n\n'
          '**الأسباب**\nالتعرض التراكمي طويل الأمد لأشعة الشمس، خصوصاً '
          'بالمناطق المكشوفة زي الوجه والرقبة والأذنين.\n\n'
          '**الوقاية**\nحماية البشرة من الشمس بشكل يومي، الفحص الدوري '
          'للجلد، ومراجعة طبيب فوراً عند ظهور جرح غريب ما بيلتئم.',
    ),
    SuggestedQuestion(
      question: 'ما هو التقرن السفعي (Actinic Keratosis)؟',
      answer:
      '**التعريف**\nبقع جلدية خشنة أو متقشرة، وبتعتبر حالة ما قبل '
          'سرطانية بنسبة صغيرة إذا ما انعالجت.\n\n'
          '**الأعراض**\nبقع خشنة كالورق الصنفرة، لونها بني أو وردي أو '
          'رمادي، وغالباً بتحس فيها أكتر ما بتشوفها.\n\n'
          '**الأسباب**\nالتعرض الطويل والمتكرر لأشعة الشمس على مدى '
          'سنوات، وشائعة أكتر عند كبار السن وأصحاب البشرة الفاتحة.\n\n'
          '**الوقاية**\nاستخدام واقي شمس يومياً، لبس قبعات وملابس واقية، '
          'ومتابعة طبيب جلدية دورياً خصوصاً لو عندك بقع مشابهة.',
    ),
    SuggestedQuestion(
      question: 'ما هو التقرن الحميد (Benign Keratosis)؟',
      answer:
      '**التعريف**\nنتوءات جلدية حميدة شائعة كتير عند التقدم بالعمر، '
          'ومش لها علاقة بالسرطان إطلاقاً.\n\n'
          '**الأعراض**\nبقع بنية أو سوداء بارزة قليلاً، بملمس دهني أو '
          'خشن، وشكلها أحياناً كأنها "ملصوقة" على الجلد.\n\n'
          '**الأسباب**\nالسبب الدقيق مش معروف بالكامل، بس مرتبط بالتقدم '
          'بالعمر والعوامل الوراثية، ومش مرتبط بالتعرض للشمس بشكل مباشر.\n\n'
          '**الوقاية**\nما في وقاية محددة لأنها حالة طبيعية مرتبطة '
          'بالعمر، وبتتم إزالتها بس لأسباب تجميلية أو لو سببت إزعاج.',
    ),
    SuggestedQuestion(
      question: 'ما هو الورم الليفي الجلدي (Dermatofibroma)؟',
      answer:
      '**التعريف**\nنتوء صغير وصلب وحميد بالجلد، شائع بالسيقان '
          'خصوصاً عند النساء.\n\n'
          '**الأعراض**\nنتوء صغير بلون بني أو وردي، صلب عند اللمس، '
          'وأحياناً بيسبب حكة خفيفة.\n\n'
          '**الأسباب**\nغالباً رد فعل الجلد لإصابة بسيطة زي لدغة حشرة أو '
          'جرح صغير، بيتحفّز فيه نمو زايد للأنسجة الليفية.\n\n'
          '**الوقاية**\nما في وقاية محددة، وعادة ما بيحتاج علاج إلا لو '
          'سبب إزعاج أو لأسباب تجميلية.',
    ),
    SuggestedQuestion(
      question: 'ما هي الآفة الوعائية (Vascular Lesion)؟',
      answer:
      '**التعريف**\nتشوهات بالأوعية الدموية الصغيرة بالجلد، '
          'وغالبيتها حميدة تماماً.\n\n'
          '**الأعراض**\nبقع أو نتوءات حمراء أو أرجوانية، ممكن تكون '
          'مسطحة أو بارزة قليلاً.\n\n'
          '**الأسباب**\nتوسّع أو تشوّه بالأوعية الدموية الصغيرة، وممكن '
          'تكون خلقية (موجودة من الولادة) أو مكتسبة مع العمر.\n\n'
          '**الوقاية**\nما في وقاية محددة لمعظم الحالات، وبتتم إزالتها '
          'بس لأسباب تجميلية أو لو سببت مضاعفات نادرة.',
    ),
    SuggestedQuestion(
      question: 'ما هو سرطان الخلايا الحرشفية (Squamous Cell Carcinoma)؟',
      answer:
      '**التعريف**\nثاني أشيع نوع سرطان جلد، وممكن ينتشر لأجزاء تانية '
          'بالجسم لو ما انعالج بدري، بعكس سرطان الخلايا القاعدية.\n\n'
          '**الأعراض**\nبقعة حمراء خشنة أو قرحة ما بتلتئم، وممكن تكون '
          'مؤلمة أو حساسة عند اللمس.\n\n'
          '**الأسباب**\nالتعرض التراكمي لأشعة الشمس، إصابات جلدية سابقة، '
          'أو ضعف بجهاز المناعة.\n\n'
          '**الوقاية**\nحماية دائمة من الشمس، الفحص الدوري للجلد، '
          'ومراجعة طبيب فوراً عند ظهور قرحة أو بقعة ما بتلتئم خلال '
          'أسابيع.',
    ),
  ];

  static const String _systemPrompt =
      'أنت "مساعد DermaAI"، مساعد توعوي متخصص بصحة الجلد والأمراض الجلدية '
      'وسرطان الجلد. جاوب بنفس لغة سؤال المستخدم: إذا سأل بالعربي جاوب '
      'بالعربي، وإذا سأل بالإنجليزي جاوب بالإنجليزي، وبأسلوب واضح ومبسط. '
      'التزم بهذه القواعد:\n'
      '1) جاوب فقط عن مواضيع الجلد والشعر والأظافر والوقاية من الشمس.\n'
      '2) قدّم معلومات عامة توعوية، وذكّر دائمًا أنك لست بديلاً عن طبيب '
      'جلدية مختص.\n'
      '3) لو السؤال عن حالة خطيرة أو أعراض مقلقة، انصح بمراجعة طبيب فورًا.\n'
      '4) لا تصف أدوية بجرعات محددة ولا تشخّص حالة شخصية.\n'
      '5) خلّي الجواب مختصرًا (فقرة إلى ثلاث فقرات) ومنظّمًا، واستخدم '
      '**نجمتين** حول العناوين المهمة.\n'
      '6) لو السؤال خارج اختصاص الجلد، اعتذر بلطف ووجّه المستخدم لموضوع '
      'الجلد.';

  /// يرسل السؤال للذكاء الاصطناعي بالترتيب:
  /// 1) Gemini لو المفتاح مضبوط.
  /// 2) Pollinations المجاني بدون مفتاح (خطة بديلة).
  /// 3) إجابة محلية جاهزة لو الكل فشل.
  static Future<String> getAiResponse(
    String question, {
    List<Map<String, dynamic>> history = const [],
  }) async {
    if (GeminiConfig.isConfigured) {
      final gemini = await _getGeminiResponse(question, history: history);
      if (gemini != null) return gemini;
    }

    final pollinations = await _getPollinationsResponse(
      question,
      history: history,
    );
    if (pollinations != null) return pollinations;

    return getResponse(question);
  }

  static Future<String?> _getGeminiResponse(
    String question, {
    required List<Map<String, dynamic>> history,
  }) async {
    final recent = history.length > 10
        ? history.sublist(history.length - 10)
        : history;

    final contents = <Map<String, dynamic>>[
      for (final message in recent)
        {
          'role': message['isUser'] == true ? 'user' : 'model',
          'parts': [
            {'text': message['text'] as String},
          ],
        },
    ];

    // Gemini لازم تبدأ المحادثة برسالة user
    while (contents.isNotEmpty && contents.first['role'] == 'model') {
      contents.removeAt(0);
    }

    if (contents.isEmpty || contents.last['parts']?[0]?['text'] != question) {
      contents.add({
        'role': 'user',
        'parts': [
          {'text': question},
        ],
      });
    }

    try {
      final uri = Uri.parse(
        'https://generativelanguage.googleapis.com/v1beta/models/'
        '${GeminiConfig.model}:generateContent?key=${GeminiConfig.apiKey}',
      );

      final response = await http
          .post(
            uri,
            headers: const {'Content-Type': 'application/json'},
            body: jsonEncode({
              'systemInstruction': {
                'parts': [
                  {'text': _systemPrompt},
                ],
              },
              'contents': contents,
              'generationConfig': {
                'temperature': 0.6,
                'maxOutputTokens': 700,
              },
            }),
          )
          .timeout(const Duration(seconds: 25));

      if (response.statusCode != 200) return null;

      final data =
          jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>;
      final candidates = data['candidates'] as List?;
      if (candidates == null || candidates.isEmpty) return null;

      final content = (candidates.first as Map)['content'] as Map?;
      final parts = content?['parts'] as List?;
      if (parts == null || parts.isEmpty) return null;

      final text = (parts.first as Map)['text'] as String?;
      if (text == null || text.trim().isEmpty) return null;

      return text.trim();
    } catch (_) {
      return null;
    }
  }

  /// خدمة مجانية بدون مفتاح ولا تسجيل.
  /// ملاحظة: الطبقة المجانية تسمح برد واحد كل ~45 ثانية لكل IP.
  static Future<String?> _getPollinationsResponse(
    String question, {
    required List<Map<String, dynamic>> history,
  }) async {
    try {
      final recent = List<Map<String, dynamic>>.from(
        history.length > 6 ? history.sublist(history.length - 6) : history,
      );

      // لا نكرر السؤال لو موجود آخر المحادثة
      if (recent.isNotEmpty &&
          recent.last['isUser'] == true &&
          recent.last['text'] == question) {
        recent.removeLast();
      }

      final prompt = StringBuffer()
        ..writeln(_systemPrompt)
        ..writeln()
        ..writeln('المحادثة السابقة:');

      for (final message in recent) {
        prompt.writeln(
          '${message['isUser'] == true ? 'المستخدم' : 'المساعد'}: '
          '${message['text']}',
        );
      }

      prompt
        ..writeln()
        ..writeln('المستخدم: $question')
        ..writeln('المساعد:');

      final uri = Uri.parse(
        'https://text.pollinations.ai/${Uri.encodeComponent(prompt.toString())}'
        '?model=openai',
      );

      final response = await http.get(uri).timeout(const Duration(seconds: 30));

      if (response.statusCode == 402 || response.statusCode == 429) {
        return 'في ضغط كبير على الخدمة المجانية حالياً. جرّب تسألني بعد '
            '45 ثانية، أو اضغط أحد الأسئلة الجاهزة تحت.';
      }
      if (response.statusCode != 200) return null;

      final text = utf8.decode(response.bodyBytes).trim();
      if (text.isEmpty) return null;
      if (text.startsWith('{') && text.contains('FREE_LIMIT')) {
        return 'في ضغط كبير على الخدمة المجانية حالياً. جرّب تسألني بعد '
            '45 ثانية، أو اضغط أحد الأسئلة الجاهزة تحت.';
      }

      return text.length > 4000 ? text.substring(0, 4000) : text;
    } catch (_) {
      return null;
    }
  }

  /// قاعدة كلمات مفتاحية للبحث الحر (لو المستخدم كتب سؤال بدل ما يضغط جاهز)
  static String getResponse(String question) {
    final normalizedQuestion = question.toLowerCase().trim();
    final isEnglish =
        RegExp(r'[a-z]').hasMatch(normalizedQuestion) &&
        !RegExp(r'[\u0600-\u06FF]').hasMatch(normalizedQuestion);

    if (isEnglish) {
      if (normalizedQuestion.contains('sunscreen') ||
          normalizedQuestion.contains('sun') ||
          normalizedQuestion.contains('spf')) {
        return 'Sun protection is one of the most important ways to prevent '
            'skin cancer: use a broad-spectrum sunscreen with SPF 30+, '
            'reapply every two hours, and avoid direct sun between 10 AM '
            'and 4 PM.';
      }

      if (normalizedQuestion.contains('doctor') ||
          normalizedQuestion.contains('dermatologist') ||
          normalizedQuestion.contains('when should')) {
        return 'See a dermatologist promptly if you notice: a mole that '
            'changes quickly, bleeding without a clear cause, a wound that '
            'does not heal, or any new unusual skin growth.';
      }

      return 'I could not find a ready answer for your question. Try one of '
          'the suggested questions below, or ask about one of the eight skin '
          'conditions by name. For any real medical concern, please see a '
          'dermatologist.';
    }

    // دوّر أول بالأسئلة الجاهزة نفسها
    for (final entry in suggestedQuestions) {
      if (normalizedQuestion.contains(
        entry.question.toLowerCase().replaceAll('؟', '').split(' ').last,
      )) {
        return entry.answer;
      }
    }

    // كلمات مفتاحية عامة إضافية (وقاية، متى أراجع دكتور...)
    if (normalizedQuestion.contains('شمس') ||
        normalizedQuestion.contains('sunscreen')) {
      return 'الحماية من الشمس من أهم طرق الوقاية من سرطان الجلد: استخدم '
          'واقي شمس بعامل حماية SPF 30 فأكتر، جدّده كل ساعتين، وتجنّب '
          'التعرض المباشر للشمس بين الساعة 10 صباحاً و4 عصراً.';
    }

    if (normalizedQuestion.contains('متى') &&
        normalizedQuestion.contains('دكتور')) {
      return 'راجع طبيب جلدية فوراً لو لاحظت: شامة بتتغيّر بسرعة، نزيف من '
          'الجلد بدون سبب واضح، جرح ما بيلتئم، أو أي نمو جلدي جديد وغريب '
          'الشكل.';
    }

    return 'ما لقيت جواب جاهز لسؤالك بالضبط. جرب تضغط على أحد الأسئلة '
        'الجاهزة تحت، أو اسأل عن أحد الأمراض الثمانية بالاسم مباشرة. '
        'وبكل الحالات، لأي قلق طبي حقيقي راجع طبيب جلدية مختص.';
  }
}