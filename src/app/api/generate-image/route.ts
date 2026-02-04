import { GoogleGenAI } from '@google/genai';
import { NextRequest, NextResponse } from 'next/server';

export async function POST(request: NextRequest) {
    try {
        const { prompt, resolution, aspectRatio, referenceImage, mimeType } = await request.json();

        if (!prompt || typeof prompt !== 'string') {
            return NextResponse.json({ error: 'Prompt is required' }, { status: 400 });
        }

        const apiKey = process.env.GEMINI_API_KEY;
        // 默认 native，或者是中转站的完整 URL
        const baseUrl = process.env.GEMINI_BASE_URL || 'native';

        if (!apiKey) {
            return NextResponse.json({ error: 'GEMINI_API_KEY not configured' }, { status: 500 });
        }

        // --- 1. 统一处理参考图片数据 (Base64 清洗) ---
        let cleanData = '';
        let finalMimeType = mimeType || 'image/jpeg';
        if (referenceImage) {
            if (referenceImage.includes('base64,')) {
                const matches = referenceImage.match(/^data:([a-zA-Z0-9]+\/[a-zA-Z0-9-.+]+);base64,(.+)$/);
                if (matches) {
                    finalMimeType = matches[1];
                    cleanData = matches[2];
                } else {
                    cleanData = referenceImage.split('base64,')[1];
                }
            } else {
                cleanData = referenceImage;
            }
        }

        // --- 2. 逻辑分支判断 ---
        if (baseUrl === 'native') {
            /**
             * 模式 A: 官方 SDK 模式 (直连 Google)
             */
            console.log('Using Native Gemini SDK...');
            const ai = new GoogleGenAI({ apiKey });
            // 注意：如果官方 429 了，考虑在 .env 切换到 gemini-1.5-flash 测试
            const model = 'gemini-3-pro-image-preview'; 

            const config = {
                responseModalities: ['IMAGE', 'TEXT'],
                imageConfig: { imageSize: resolution || '1K' },
            } as any;

            const parts: any[] = [{ text: prompt }];
            if (referenceImage) {
                parts.push({
                    inlineData: { mimeType: finalMimeType, data: cleanData }
                });
            }

            const response = await ai.models.generateContentStream({
                model,
                config,
                contents: [{ role: 'user', parts }],
            });

            let imageData = null;
            let textResponse = '';

            for await (const chunk of response) {
                if (!chunk.candidates?.[0]?.content?.parts) continue;
                for (const part of chunk.candidates[0].content.parts) {
                    if (part.inlineData) {
                        imageData = `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
                    } else if (part.text) {
                        textResponse += part.text;
                    }
                }
            }

            return NextResponse.json({ imageData, textResponse });

        } else {
            /**
             * 模式 B: 中转站模式 (兼容 URL 和 Base64)
             */
            console.log('Using Custom Proxy Endpoint:', baseUrl);
            
            const requestBody = {
                model: "gemini-3-pro-image-preview",
                messages: [
                    {
                        role: "user",
                        content: referenceImage 
                            ? [
                                { type: "text", text: prompt },
                                { type: "image_url", image_url: { url: `data:${finalMimeType};base64,${cleanData}` } }
                              ]
                            : prompt
                    }
                ],
                stream: false,
                temperature: 0.7
            };

            const response = await fetch(baseUrl, {
                method: 'POST',
                headers: {
                    'Authorization': `Bearer ${apiKey}`,
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(requestBody),
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.error?.message || `Proxy Error: ${response.status}`);
            }

            const data = await response.json();
            const textContent = (data.choices?.[0]?.message?.content || '').trim();

            let imageData = null;

            // --- 识别返回的是 URL 还是 Base64 ---
            
            // 场景 1: 返回的是标准 URL (http...)
            if (textContent.startsWith('http')) {
                console.log('Detected Image URL from Proxy');
                imageData = textContent; 
            } 
            // 场景 2: 返回的是包含 Data URI 的 Base64
            else if (textContent.includes('data:image')) {
                const match = textContent.match(/data:image\/[^;]+;base64,[^"'\s\)]+/);
                imageData = match ? match[0] : null;
            } 
            // 场景 3: 返回的是纯 Base64 字符串 (无 Data URI 头)
            else if (textContent.length > 500) {
                console.log('Detected raw Base64 from Proxy');
                imageData = `data:image/png;base64,${textContent}`;
            }

            return NextResponse.json({
                imageData, // 前端可以直接把这个值赋给 <img src={imageData} />
                textResponse: imageData ? "Image generated successfully" : textContent
            });
        }

    } catch (error: any) {
        console.error('Gemini API Route Error:', error);
        return NextResponse.json(
            { error: 'Generation failed', details: error.message },
            { status: 500 }
        );
    }
}