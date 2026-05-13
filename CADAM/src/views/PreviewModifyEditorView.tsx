import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Content, Message, Parameter } from '@shared/types';
import ModifyView from './ModifyView';
import { CurrentMessageContext } from '@/contexts/CurrentMessageContext';
import { parseOpenSCADParameters } from '@/utils/openscadParser';

const DEMO_SCAD_URL = '/cadam/samples/demo.scad';

const FIXED_AI_TEXT = `I've analyzed your 3D model and created a parametric version based on it. Here's what I've done:

1. **Extracted the base shape** from your STL file
2. **Created a parametric enclosure** with adjustable dimensions
3. **Added customizable features** like wall thickness, holes, and corner radii

You can tweak the parameters on the right panel to adjust the design to your needs. The model will update in real-time!

Let me know if you'd like me to make any other adjustments to the design.`;

function buildTreeNodes(messages: Message[]): any[] {
  if (messages.length === 0) return [];
  return messages.map((msg, index) => ({
    ...msg,
    children: index < messages.length - 1 ? [messages[index + 1].id] : [],
    siblings: [msg],
    parent_message_id: index === 0 ? null : messages[index - 1].id,
  }));
}

export default function PreviewModifyEditorView() {
  const [parameters, setParameters] = useState<Parameter[]>([]);
  const [scadCode, setScadCode] = useState<string>('');
  const [currentOutput, setCurrentOutput] = useState<Blob | undefined>();
  const [color, setColor] = useState('#00A6FF');
  const [isLoaded, setIsLoaded] = useState(false);

  // Ref to hold latest message to avoid stale closures in changeParameters
  const currentMessageRef = useRef<Message | null>(null);
  const scadCodeRef = useRef(scadCode);
  useEffect(() => { scadCodeRef.current = scadCode; }, [scadCode]);

  const [currentMessage, setCurrentMessage] = useState<Message | null>(null);
  useEffect(() => { currentMessageRef.current = currentMessage; }, [currentMessage]);

  // Load demo SCAD file
  useEffect(() => {
    let cancelled = false;
    
    (async () => {
      try {
        const response = await fetch(DEMO_SCAD_URL);
        const code = await response.text();
        if (cancelled) return;

        setScadCode(code);
        scadCodeRef.current = code;

        const parsedParams = parseOpenSCADParameters(code);
        setParameters(parsedParams);

        // Create currentMessage with the demo SCAD code
        const msg: Message = {
          id: 'preview-ai-msg',
          role: 'assistant',
          content: {
            text: FIXED_AI_TEXT,
            artifact: {
              title: 'Parametric Enclosure',
              version: '1.0',
              code: code,
              parameters: parsedParams,
              suggestions: [
                'Make the walls thicker',
                'Add more mounting holes',
                'Increase the corner radius',
                'Make it taller',
              ],
            },
          },
          conversation_id: 'preview-conv',
          created_at: new Date().toISOString(),
          parent_message_id: 'preview-user-msg',
          rating: null,
        };

        setCurrentMessage(msg);
        currentMessageRef.current = msg;
        setIsLoaded(true);
      } catch (err) {
        console.error('Failed to load demo SCAD:', err);
      }
    })();

    return () => { cancelled = true; };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // User message — no mesh field to avoid Supabase queries
  const userMessage: Message = useMemo(() => ({
    id: 'preview-user-msg',
    role: 'user',
    content: { text: 'Can you create a parametric model based on this STL?' },
    conversation_id: 'preview-conv',
    created_at: new Date().toISOString(),
    parent_message_id: null,
    rating: null,
  }), []);

  // Flat messages
  const flatMessages = useMemo((): Message[] => {
    if (!isLoaded) return [];
    return [userMessage, {
      id: 'preview-ai-msg',
      role: 'assistant',
      content: {
        text: FIXED_AI_TEXT,
        artifact: {
          title: 'Parametric Enclosure',
          version: '1.0',
          code: scadCode,
          parameters,
          suggestions: ['Make the walls thicker', 'Add more mounting holes', 'Increase the corner radius', 'Make it taller'],
        },
      },
      conversation_id: 'preview-conv',
      created_at: new Date().toISOString(),
      parent_message_id: 'preview-user-msg',
      rating: null,
    }];
  }, [isLoaded, scadCode, parameters]); // eslint-disable-line react-hooks/exhaustive-deps

  const fakeMessages = useMemo(() => buildTreeNodes(flatMessages), [flatMessages]);

  // Submit parameter changes — wraps ParametricPreviewSection recompile
  const changeParameters = useCallback(
    (_message: Message | null, updatedParameters: Parameter[]) => {
      setParameters(updatedParameters);

      // Update currentMessage artifact so ParametricPreviewSection detects new code
      setCurrentMessage((prev) => {
        if (!prev) return prev;
        let newCode = scadCodeRef.current;
        // Apply parameter values to the scad code
        updatedParameters.forEach((param) => {
          newCode = newCode.replace(
            new RegExp(`(${param.name}\\s*=\\s*)[^;]+;`),
            `$1${param.value};`,
          );
        });
        // Also update scadCode state for next change
        setScadCode(newCode);
        scadCodeRef.current = newCode;

        return {
          ...prev,
          content: {
            ...prev.content,
            artifact: {
              ...prev.content.artifact!,
              parameters: updatedParameters,
              code: newCode,
            },
          },
        };
      });
    },
    [],
  );

  const sendMessage = useCallback((_content: Content) => {
    console.log('Preview: Send message (blocked)', _content);
  }, []);

  const editMessage = useCallback((_message: Message) => {
    console.log('Preview: Edit message (blocked)', _message);
  }, []);

  const retryMessage = useCallback(({ id }: { model: string; id: string }) => {
    console.log('Preview: Retry message (blocked)', id);
  }, []);

  const stopGenerating = useCallback(() => {
    console.log('Preview: Stop generating (blocked)');
  }, []);

  if (!isLoaded) {
    return (
      <div className="flex h-full w-full items-center justify-center bg-[#292828]">
        <div className="flex flex-col items-center gap-3">
          <div className="h-8 w-8 animate-spin rounded-full border-2 border-adam-blue border-t-transparent" />
          <p className="text-sm text-gray-400">Loading demo model...</p>
        </div>
      </div>
    );
  }

  return (
    <CurrentMessageContext.Provider value={{ currentMessage, setCurrentMessage }}>
      <ModifyView
        messages={fakeMessages}
        sendMessage={sendMessage}
        editMessage={editMessage}
        retryMessage={retryMessage}
        isLoading={false}
        currentOutput={currentOutput}
        setCurrentOutput={setCurrentOutput}
        color={color}
        setColor={setColor}
        changeParameters={changeParameters}
        stopGenerating={stopGenerating}
        limitReached={false}
        analysisData={null}
        isAnalysisRunning={false}
        onRunAnalysis={() => {}}
        openscadVerifications={undefined}
        isOpenSCADCompiling={false}
      />
    </CurrentMessageContext.Provider>
  );
}
