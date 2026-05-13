import { ChatSection } from '@/components/chat/ChatSection';
import { ParameterSection } from '@/components/parameter/ParameterSection';
import { DebugAnalysisPanel } from '@/components/viewer/DebugAnalysisPanel';
import { AnalysisResult } from '@/services/modifyChatService';
import { Content, Message, Model, Parameter } from '@shared/types';
import { useRef, useState, useMemo, useCallback } from 'react';
import {
  ImperativePanelHandle,
  Panel,
  PanelGroup,
  PanelResizeHandle,
} from 'react-resizable-panels';
import { useCurrentMessage } from '@/contexts/CurrentMessageContext';
import { useMediaQuery } from '@/hooks/useMediaQuery';
import { Button } from '@/components/ui/button';
import { ChevronsRight } from 'lucide-react';
import { TreeNode } from '@shared/Tree';
import { ParametricPreviewSection } from '@/components/viewer/ParametricPreviewSection';
import { VerificationResult } from '@/hooks/useModifyOpenSCAD';

// Panel size constants inherited from ParametricView
const PANEL_SIZES = {
  CHAT: {
    DEFAULT: 30,
    MIN: 384,
    MAX: 550,
  },
  PREVIEW: {
    DEFAULT: 45,
    MIN: 20,
  },
  PARAMETERS: {
    DEFAULT: 30,
    MIN: 320,
    MAX: 384,
  },
} as const;

interface ModifyViewProps {
  messages: TreeNode<Message>[];
  sendMessage?: (content: Content) => void;
  editMessage?: (message: Message) => void;
  retryMessage?: ({ model, id }: { model: Model; id: string }) => void;
  isLoading: boolean;
  currentOutput: Blob | undefined;
  setCurrentOutput: (output: Blob | undefined) => void;
  color: string;
  limitReached?: boolean;
  setColor: (color: string) => void;
  changeParameters: (message: Message | null, parameters: Parameter[]) => void;
  stopGenerating?: () => void;
  // Debug analysis props
  analysisData: AnalysisResult | null;
  isAnalysisRunning: boolean;
  onRunAnalysis: () => void;
  // OpenSCAD verification props
  openscadVerifications?: Map<string, VerificationResult>;
  isOpenSCADCompiling?: boolean;
}

export default function ModifyView({
  messages,
  sendMessage,
  editMessage,
  retryMessage,
  isLoading,
  currentOutput,
  setCurrentOutput,
  color,
  setColor,
  limitReached = false,
  changeParameters,
  stopGenerating,
  analysisData,
  isAnalysisRunning,
  onRunAnalysis,
  openscadVerifications,
  isOpenSCADCompiling,
}: ModifyViewProps) {
  const isTabletOrMobile = useMediaQuery('(max-width: 1024px)');
  const { currentMessage } = useCurrentMessage();
  const [isParametersPanelCollapsed, setIsParametersPanelCollapsed] =
    useState(false);
  const [isChatCollapsed, setIsChatCollapsed] = useState(false);
  const chatPanelRef = useRef<ImperativePanelHandle>(null);
  const parameterPanelRef = useRef<ImperativePanelHandle>(null);
  const resizeObserverRef = useRef<ResizeObserver | null>(null);
  const [containerWidth, setContainerWidth] = useState(0);

  const setContainerRef = useCallback((element: HTMLDivElement) => {
    if (!element) return;
    setContainerWidth(element.offsetWidth);
    resizeObserverRef.current = new ResizeObserver(() => {
      setContainerWidth(element.offsetWidth);
    });
    resizeObserverRef.current.observe(element);
    return () => {
      if (resizeObserverRef.current) {
        resizeObserverRef.current.disconnect();
        resizeObserverRef.current = null;
      }
    };
  }, []);

  const chatPanelSizes = useMemo(() => {
    if (containerWidth === 0)
      return { defaultSize: 30, minSize: 0, maxSize: 100 };
    const minSize = (PANEL_SIZES.CHAT.MIN / containerWidth) * 100;
    const maxSize = (PANEL_SIZES.CHAT.MAX / containerWidth) * 100;
    const defaultSize = Math.min(Math.max(PANEL_SIZES.CHAT.DEFAULT, minSize), maxSize);
    return { defaultSize, minSize, maxSize };
  }, [containerWidth]);

  const parametersPanelSizes = useMemo(() => {
    if (containerWidth === 0)
      return { defaultSize: 25, minSize: 15, maxSize: 30 };
    const chatMinPixels = PANEL_SIZES.CHAT.MIN;
    const previewMinPixels = (PANEL_SIZES.PREVIEW.MIN / 100) * containerWidth;
    const availableForParameters = containerWidth - chatMinPixels - previewMinPixels;
    const maxPixelsAvailable = Math.min(PANEL_SIZES.PARAMETERS.MAX, availableForParameters);
    const minSize = (PANEL_SIZES.PARAMETERS.MIN / containerWidth) * 100;
    const maxSize = (maxPixelsAvailable / containerWidth) * 100;
    const defaultSize = Math.min(Math.max(PANEL_SIZES.PARAMETERS.DEFAULT, minSize), maxSize);
    return { defaultSize, minSize, maxSize };
  }, [containerWidth]);

  const handleChatCollapse = () => chatPanelRef.current?.collapse();
  const handleChatExpand = () => chatPanelRef.current?.expand();
  const handleParametersCollapse = () => parameterPanelRef.current?.collapse();
  const handleParametersExpand = () => parameterPanelRef.current?.expand();

  return (
    <div
      className="flex h-full w-full overflow-hidden bg-[#292828]"
      ref={setContainerRef}
    >
      {isTabletOrMobile ? (
        <div className="relative h-full w-full">
          <ChatSection
            messages={messages ?? []}
            isLoading={isLoading}
            onSendMessage={sendMessage}
            onEdit={editMessage}
            stopGenerating={stopGenerating}
            retryMessage={retryMessage}
          />
        </div>
      ) : (
        <PanelGroup
          direction="horizontal"
          className="h-full w-full"
          autoSaveId="modify-panels"
        >
          <Panel
            collapsible
            ref={chatPanelRef}
            onCollapse={() => setIsChatCollapsed(true)}
            onExpand={() => setIsChatCollapsed(false)}
            defaultSize={chatPanelSizes.defaultSize}
            minSize={chatPanelSizes.minSize}
            maxSize={chatPanelSizes.maxSize}
            id="chat-panel"
            order={0}
          >
            <ChatSection
              messages={messages ?? []}
              isLoading={isLoading}
              onSendMessage={sendMessage}
              onEdit={editMessage}
              stopGenerating={stopGenerating}
              retryMessage={retryMessage}
            />
          </Panel>
          <PanelResizeHandle className="resize-handle group relative">
            {!isChatCollapsed && (
              <div className="absolute left-1 top-1/2 z-50 -translate-y-1/2 opacity-0 transition-opacity duration-200 group-hover:opacity-100">
                <Button variant="ghost" onClick={handleChatCollapse} className="p-2">
                  <ChevronsRight className="h-5 w-5 rotate-180" />
                </Button>
              </div>
            )}
            {isChatCollapsed && (
              <div className="absolute left-0 top-1/2 z-50 -translate-y-1/2">
                <Button onClick={handleChatExpand} className="flex h-[100px] w-9 flex-col items-center rounded-l-none rounded-r-lg bg-adam-bg-secondary-dark px-1.5 py-2">
                  <ChevronsRight className="h-5 w-5 text-white" />
                  <span className="rotate-90 transform text-center text-sm font-semibold text-white">Chat</span>
                </Button>
              </div>
            )}
          </PanelResizeHandle>
          
          <Panel
            defaultSize={PANEL_SIZES.PREVIEW.DEFAULT}
            minSize={PANEL_SIZES.PREVIEW.MIN}
            id="preview-panel"
            order={1}
          >
            <ParametricPreviewSection
              isLoading={isLoading}
              onOutputChange={setCurrentOutput}
              color={color}
            />
          </Panel>

          {/* Debug Analysis Panel - only show when analysis data is available */}
          {(analysisData !== null || (openscadVerifications && openscadVerifications.size > 0)) && (
            <>
              <PanelResizeHandle className="resize-handle group relative" />
              <Panel
                defaultSize={20}
                minSize={15}
                maxSize={30}
                id="debug-analysis-panel"
                order={2}
              >
                <DebugAnalysisPanel
                  data={analysisData}
                  isRunning={isAnalysisRunning}
                  onAnalyze={onRunAnalysis}
                  openscadVerifications={openscadVerifications}
                  isOpenSCADCompiling={isOpenSCADCompiling}
                />
              </Panel>
            </>
          )}
          
          <PanelResizeHandle className="resize-handle group relative" />
          
          <Panel
            collapsible
            ref={parameterPanelRef}
            onCollapse={() => setIsParametersPanelCollapsed(true)}
            onExpand={() => setIsParametersPanelCollapsed(false)}
            defaultSize={parametersPanelSizes.defaultSize}
            minSize={parametersPanelSizes.minSize}
            maxSize={parametersPanelSizes.maxSize}
            id="parameters-panel"
            order={3}
          >
            <div className="relative h-full bg-[#1e1e1e] border-l border-[#2a2a2a]">
              <ParameterSection
                parameters={currentMessage?.content.artifact?.parameters ?? []}
                onSubmit={changeParameters}
                currentOutput={currentOutput}
                color={color}
                setColor={setColor}
              />
            </div>
          </Panel>
        </PanelGroup>
      )}
    </div>
  );
}
