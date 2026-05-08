import React, {
  useState,
  useRef,
  ChangeEvent,
  KeyboardEvent,
  useEffect,
  useMemo,
  useCallback,
} from 'react';
import {
  ArrowUp,
  ImagePlus,
  Images,
  Loader2,
  Square,
  CircleX,
  Wand2,
  Box,
  X,
  Folder,
  Edit3
} from 'lucide-react';
import { cn, CREATIVE_MODELS, PARAMETRIC_MODELS } from '@/lib/utils';
import { Content, CreativeModel, MeshFileType, Model } from '@shared/types';
import {
  shouldShowPolygonControls,
  getModelDefaultPolygonCount,
  getMaxPolygonCount,
} from '@/constants/meshConstants';

const shouldShowQuadsControls = (model: Model): boolean => {
  return shouldShowPolygonControls(model as CreativeModel);
};
import { MessageItem } from '../types/misc.ts';
import { useToast } from '@/hooks/use-toast';
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip';
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from '@/components/ui/popover';
import { Slider } from '@/components/ui/slider';
import { Input } from '@/components/ui/input';
import { useMutation } from '@tanstack/react-query';
import { supabase } from '@/lib/supabase';
import { useAuth } from '@/contexts/AuthContext';
import { ModelSelector } from '@/components/ModelSelector';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Avatar } from '@/components/ui/avatar';
import { useItemSelection } from '@/hooks/useItemSelection';
import {
  generatePreview,
  parseSTL,
  renderMultipleAngles,
  BoundingBox,
} from '@/utils/meshUtils';
import { useMeshFiles } from '@/contexts/MeshFilesContext';
import { AnimatePresence, motion } from 'framer-motion';
import { STLLoadIcon } from '@/components/icons/CompanyIcons';
interface TextAreaChatProps {
  type: 'parametric' | 'creative'| 'modify';
  onSubmit: (content: Content) => void;
  onFocus?: () => void;
  isLoading?: boolean;
  placeholder?: string;
  stopGenerating?: () => void;
  disabled?: boolean;
  model: Model;
  setModel: (model: Model) => void;
  showPromptGenerator?: boolean;
  showFullLabels?: boolean;
  onTypeChange?: (type: 'parametric' | 'creative'| 'modify') => void;
  conversation: {
    id: string;
    user_id: string;
  };
}

const QuadsPolysSvg = ({ color = '#D7D7D7' }: { color?: string }) => (
  <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none">
    <path d="M8 2V14" stroke={color} strokeLinecap="round" strokeLinejoin="round"/>
    <path d="M2 8H14" stroke={color} strokeLinecap="round" strokeLinejoin="round"/>
    <path d="M12.6667 2H3.33333C2.59695 2 2 2.59695 2 3.33333V12.6667C2 13.403 2.59695 14 3.33333 14H12.6667C13.403 14 14 13.403 14 12.6667V3.33333C14 2.59695 13.403 2 12.6667 2Z" stroke={color} strokeLinecap="round" strokeLinejoin="round"/>
  </svg>
);

const PolygonCountSvg = ({ color = '#D7D7D7' }: { color?: string }) => (
  <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none">
    <g clipPath="url(#clip0_17634_35890)">
      <path d="M1.66651 11.2524C1.58733 11.2062 1.51853 11.1441 1.46442 11.0701C1.41031 10.9961 1.37205 10.9117 1.35203 10.8222C1.33201 10.7328 1.33065 10.6401 1.34806 10.5501C1.36546 10.4601 1.40125 10.3746 1.45317 10.2991L7.45317 1.61908C7.51461 1.53106 7.5964 1.45917 7.69157 1.40954C7.78675 1.3599 7.8925 1.33398 7.99984 1.33398C8.10718 1.33398 8.21294 1.3599 8.30811 1.40954C8.40329 1.45917 8.48507 1.53106 8.54651 1.61908L14.5465 10.2924C14.5996 1p10.3682 14.6363 10.4542 14.6543 10.5449C14.6723 10.6356 14.6712 10.7291 14.6512 10.8194C14.6311 10.9097 14.5925 10.9948 14.5377 11.0693C14.483 11.1439 14.4133 11.2062 14.3332 11.2524L8.65984 14.4924C8.45874 14.607 8.23128 14.6672 7.99984 14.6672C7.7684 14.6672 7.54094 14.607 7.33984 14.4924L1.66651 11.2524Z" stroke={color} strokeLinecap="round" strokeLinejoin="round"/>
      <path d="M8 1.33398V14.6673" stroke={color} strokeLinecap="round" strokeLinejoin="round"/>
    </g>
    <defs><clipPath id="clip0_17634_35890"><rect width="16" height="16" fill="white"/></clipPath></defs>
  </svg>
);

type PolygonInputState = { type: 'idle' } | { type: 'editing'; value: string };

interface PolygonButtonProps {
  polygonCount: number;
  meshTopology: 'quads' | 'polys';
  model: Model;
  showFullLabels: boolean;
  isLoading: boolean;
  disabled: boolean;
  onPolygonCountChange: (count: number) => void;
  onReset: () => void;
}

interface QuadsButtonProps {
  meshTopology: 'quads' | 'polys';
  showFullLabels: boolean;
  isLoading: boolean;
  disabled: boolean;
  onToggle: () => void;
}

const QuadsButton = ({ meshTopology, showFullLabels, isLoading, disabled, onToggle }: QuadsButtonProps) => {
  const isQuadsEnabled = meshTopology === 'quads';
  const buttonContent = (
    <button onClick={onToggle} disabled={isLoading || disabled} aria-pressed={isQuadsEnabled}
      className={cn('flex h-8 items-center gap-2 rounded-full border px-2 text-sm transition-colors duration-200',
        'hover:bg-adam-bg-secondary-dark focus:outline-none focus-visible:outline-none focus-visible:ring-0',
        'items-center justify-center',
        isQuadsEnabled ? 'border-transparent bg-adam-blue-dark/15 hover:bg-adam-blue-dark/20' : 'border-[#2a2a2a] bg-transparent',
        showFullLabels && 'pr-[8px]')}>
      <QuadsPolysSvg color={isQuadsEnabled ? '#00A6FF' : '#D7D7D7'} />
      {showFullLabels && <span className={cn('hidden text-xs text-adam-text-primary lg:inline', isQuadsEnabled && 'text-[#00A6FF]')}>Quads</span>}
    </button>
  );
  if (showFullLabels) return buttonContent;
  return (<Tooltip><TooltipTrigger asChild>{buttonContent}</TooltipTrigger><TooltipContent>{isQuadsEnabled ? 'Quad topology enabled' : 'Enable quad topology'}</TooltipContent></Tooltip>);
};

const PolygonButton = ({ polygonCount, meshTopology, model, showFullLabels, isLoading, disabled, onPolygonCountChange, onReset }: PolygonButtonProps) => {
  const maxPolygonCount = getMaxPolygonCount(model as CreativeModel, meshTopology);
  const defaultPolygonCount = getModelDefaultPolygonCount(model as CreativeModel, meshTopology);
  const maxInputValue = Math.floor(maxPolygonCount / 1000);
  const isCustom = polygonCount !== defaultPolygonCount;
  const [isPopoverOpen, setIsPopoverOpen] = useState(false);
  const [isSliderDragging, setIsSliderDragging] = useState(false);
  const [closeGuardUntil, setCloseGuardUntil] = useState<number>(0);
  const [inputState, setInputState] = useState<PolygonInputState>({ type: 'idle' });
  const formatPolygonCount = (count: number) => count >= 1000 ? `${Math.floor(count / 1000)}K` : count.toString();
  const handleSliderChange = (value: number[]) => { onPolygonCountChange(value[0]); };
  const handleInputStart = (e: React.FocusEvent<HTMLInputElement>) => { setInputState({ type: 'editing', value: Math.floor(polygonCount / 1000).toString() }); e.target.select(); };
  const handleInputChange = (value: string) => { if (inputState.type === 'editing') { if (value === '' || (/^\d+$/.test(value) && parseInt(value, 10) >= 0)) setInputState({ type: 'editing', value }); } };
  const handleInputComplete = () => {
    if (inputState.type === 'editing') { const numValue = parseInt(inputState.value, 10); if (!isNaN(numValue) && numValue >= 1 && numValue <= maxInputValue) onPolygonCountChange(numValue * 1000); setInputState({ type: 'idle' }); }
  };
  const handleInputKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => { if (e.key === 'Enter') { e.preventDefault(); handleInputComplete(); setIsPopoverOpen(false); } };
  const buttonContent = (
    <button onClick={() => setIsPopoverOpen(true)} disabled={isLoading || disabled}
      className={cn('flex h-8 items-center gap-[6px] rounded-full border px-2 text-sm transition-colors duration-200',
        'hover:bg-adam-bg-secondary-dark focus:outline-none focus-visible:outline-none focus-visible:ring-0', 'items-center justify-center',
        isPopoverOpen && (!isCustom || (inputState.type === 'editing' && inputState.value === '')) ? 'border-transparent bg-adam-neutral-800 hover:bg-adam-neutral-700'
          : isCustom ? 'border-transparent bg-adam-blue-dark/15 hover:bg-adam-blue-dark/20' : 'border-[#2a2a2a] bg-transparent',
        isCustom && 'pr-[10px]')}>
      <PolygonCountSvg color={isCustom ? '#00A6FF' : '#D7D7D7'} />
      {showFullLabels && <span className={cn('hidden text-xs lg:inline', isCustom ? 'text-[#00A6FF]' : 'text-adam-text-primary')}>{isCustom ? formatPolygonCount(polygonCount) : 'Polygons'}</span>}
      {isCustom && <span className="ml-0.5 flex h-3.5 w-3.5 items-center justify-center" title={`Reset to default (${formatPolygonCount(defaultPolygonCount)})`}><X className="h-3.5 w-3.5 cursor-pointer text-[#00A6FF] transition-opacity hover:opacity-70" onClick={(e) => { e.stopPropagation(); onReset(); }} /></span>}
    </button>
  );
  const popoverContent = (
    <PopoverContent align="start" className="flex w-56 flex-col items-start gap-3 self-stretch rounded-full border-0 bg-adam-neutral-700 p-2 shadow-none"
      onOpenAutoFocus={(e) => e.preventDefault()}
      onInteractOutside={(e) => { if (isSliderDragging || Date.now() < closeGuardUntil) e.preventDefault(); }}>
      <div className="flex w-full flex-col gap-3">
        <div className="flex h-6 items-center gap-3" data-polygon-popover-interactive>
          <Slider value={[Math.max(1000, polygonCount)]} defaultValue={[defaultPolygonCount]}
            onValueChange={handleSliderChange} onValueCommit={handleSliderChange}
            max={maxPolygonCount} min={1000} step={1000} hideDefaultMarker variant="capsule" className="flex-1"
            onPointerDown={() => setIsSliderDragging(true)} onPointerUp={() => { setIsSliderDragging(false); setCloseGuardUntil(Date.now() + 150); }} />
          <div className="flex items-center gap-1 pr-2">
            <Input type="text" value={inputState.type === 'editing' ? inputState.value : Math.floor(polygonCount / 1000).toString()}
              onChange={(e) => handleInputChange(e.target.value)} onFocus={(e) => handleInputStart(e)} onBlur={handleInputComplete}
              onKeyDown={handleInputKeyDown} onClick={(e) => { e.stopPropagation(); (e.target as HTMLInputElement).select(); }}
              onMouseDown={(e) => e.stopPropagation()}
              className="h-6 w-12 rounded-md border border-adam-neutral-700 bg-adam-neutral-800 px-1 py-0 text-center text-xs text-adam-text-primary selection:bg-[#70B8FF7A] selection:text-white focus:ring-1 focus:ring-adam-blue/20"/>
            <span className="text-xs">k</span>
          </div>
        </div>
      </div>
    </PopoverContent>
  );
  if (showFullLabels) return (<div className="flex items-center gap-1"><Popover open={isPopoverOpen} onOpenChange={setIsPopoverOpen}><PopoverTrigger asChild>{buttonContent}</PopoverTrigger>{popoverContent}</Popover></div>);
  return (<div className="flex items-center gap-1"><Tooltip><TooltipTrigger asChild><div><Popover open={isPopoverOpen} onOpenChange={setIsPopoverOpen}><PopoverTrigger asChild>{buttonContent}</PopoverTrigger>{popoverContent}</Popover></div></TooltipTrigger><TooltipContent>Adjust poly count</TooltipContent></Tooltip></div>);
};

const SUPPORTED_MESH_EXTENSIONS = ['.glb', '.stl', '.obj', '.fbx'] as const;
const VALID_IMAGE_FORMATS = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];

const getMeshFileType = (filename: string): MeshFileType => {
  const lowerFilename = filename.toLowerCase();
  if (lowerFilename.endsWith('.stl')) return 'stl';
  if (lowerFilename.endsWith('.obj')) return 'obj';
  if (lowerFilename.endsWith('.fbx')) return 'fbx';
  return 'glb';
};

const isSupportedMeshFile = (filename: string, type: 'creative' | 'parametric'|'modify'): boolean => {
  const lowerFilename = filename.toLowerCase();
  if (type === 'creative') return SUPPORTED_MESH_EXTENSIONS.some((ext) => lowerFilename.endsWith(ext));
  return lowerFilename.endsWith('.stl');
};

function TextAreaChat({ onSubmit, onFocus, isLoading = false, placeholder = 'What can Adam help you build today?', type, stopGenerating, disabled = false, model, setModel, showPromptGenerator = false, showFullLabels = false, onTypeChange, conversation }: TextAreaChatProps) {
  const [isFocused, setIsFocused] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [input, setInput] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [isDragHover, setIsDragHover] = useState(false);
  const [isGeneratingPrompt, setIsGeneratingPrompt] = useState(false);
  const [dropMessageOpacityClass, setDropMessageOpacityClass] = useState('opacity-0 pointer-events-none');
  const [dropMessageTransitionClass, setDropMessageTransitionClass] = useState('');
  const prevIsDraggingRef = useRef(isDragging);
  const { toast } = useToast();
  const { session } = useAuth();
  const { images, mesh, setImages, setMesh } = useItemSelection();
  const meshFiles = useMeshFiles();
  const stlFileInputRef = useRef<HTMLInputElement>(null);

  // 🟢 核心：pendingMeshRef 同步保存 mesh 引用，不受 React 异步更新影响
  const pendingMeshRef = useRef<{ id: string; fileType: MeshFileType } | null>(null);
  // State flag to reliably track STL upload intent
  const [stlUploadInitiated, setStlUploadInitiated] = useState(false);

  // Parametric mode: bounding box and filename from STL parsing
  const [meshBoundingBox, setMeshBoundingBox] = useState<BoundingBox | null>(null);
  const [meshFilename, setMeshFilename] = useState<string | null>(null);

  const [meshTopology, setMeshTopology] = useState<'quads' | 'polys'>(() => {
    if (typeof window !== 'undefined') {
      const stored = localStorage.getItem('adam-mesh-topology');
      return stored === 'quads' ? 'quads' : 'polys';
    }
    return 'polys';
  });

  const [polygonOverrides, setPolygonOverrides] = useState<Record<string, number>>(() => {
    if (typeof window !== 'undefined') {
      try {
        const stored = localStorage.getItem('adam-polygon-overrides');
        if (stored) {
          const parsed = JSON.parse(stored);
          if (typeof parsed === 'object' && parsed !== null) {
            const isValid = Object.entries(parsed).every(([key, value]) => typeof key === 'string' && typeof value === 'number');
            return isValid ? parsed : {};
          }
        }
      } catch (error) {
        console.warn('Failed to parse polygon overrides from localStorage, resetting:', error);
        localStorage.removeItem('adam-polygon-overrides');
      }
    }
    return {};
  });

  const setPolygonCountForCurrentModel = useCallback((count: number) => {
    if (type !== 'creative') return;
    const modelTopologyKey = `${model}-${meshTopology}`;
    const defaultCount = getModelDefaultPolygonCount(model as CreativeModel, meshTopology);
    if (count === defaultCount) {
      setPolygonOverrides((prev) => { const { [modelTopologyKey]: _, ...rest } = prev; return rest; });
    } else {
      setPolygonOverrides((prev) => ({ ...prev, [modelTopologyKey]: count }));
    }
  }, [model, meshTopology, type]);

  const handleMeshTopologyChange = useCallback((newTopology: 'quads' | 'polys') => {
    setMeshTopology(newTopology);
    const modelSpecificDefault = getModelDefaultPolygonCount(model as CreativeModel, newTopology);
    setPolygonCountForCurrentModel(modelSpecificDefault);
  }, [setPolygonCountForCurrentModel, model]);

  const polygonCount = useMemo(() => {
    if (type !== 'creative') return 0;
    const modelTopologyKey = `${model}-${meshTopology}`;
    const userOverride = polygonOverrides[modelTopologyKey];
    return userOverride ?? getModelDefaultPolygonCount(model as CreativeModel, meshTopology);
  }, [model, meshTopology, polygonOverrides, type]);

  useEffect(() => {
    if (typeof window !== 'undefined') localStorage.setItem('adam-polygon-overrides', JSON.stringify(polygonOverrides));
  }, [polygonOverrides]);

  useEffect(() => { if (typeof window !== 'undefined') localStorage.setItem('adam-mesh-topology', meshTopology); }, [meshTopology]);
  useEffect(() => { console.log('🟢 mesh state changed:', mesh); }, [mesh]);

  const resetPolygonCount = useCallback(() => {
    const modelTopologyKey = `${model}-${meshTopology}`;
    setPolygonOverrides((prev) => { const { [modelTopologyKey]: _, ...rest } = prev; return rest; });
  }, [model, meshTopology]);

  useEffect(() => { if (type !== 'creative') return; setPolygonOverrides({}); }, [model, type]);

  const maxPolygonCount = type === 'creative' ? getMaxPolygonCount(model as CreativeModel, meshTopology) : 0;

  const topDropZoneRef = useRef<HTMLDivElement>(null);
  const textAreaContainerZoneRef = useRef<HTMLDivElement>(null);

  const itemAnimationVariants = { initial: { opacity: 0, scale: 0.8 }, animate: { opacity: 1, scale: 1 }, exit: { opacity: 0, scale: 0.8 } };

  const memoizedModels = useMemo(() => {
    // 使用 type prop 决定 model 列表（父组件保证正确）
    if (type === 'creative') return CREATIVE_MODELS;
    return PARAMETRIC_MODELS;
  }, [type]);

  const computeTargetPlaceholder = useCallback(() => {
    if (type === 'creative') {
      if (images.length > 0) return 'Edit uploaded image...';
      if (model === 'quality') return 'Make a rough 3D asset...';
      if (model === 'fast') return 'Make a textureless 3D asset...';
      if (model === 'ultra') return 'Make a production ready 3D asset...';
      return 'Speak anything into existence...';
    }
    return placeholder;
  }, [type, images.length, placeholder, model]);

  const [placeholderAnim, setPlaceholderAnim] = useState('');
  const [placeholderOpacity, setPlaceholderOpacity] = useState(1);
  const placeholderRef = useRef('');

  const startCrossfade = (target: string) => {
    placeholderRef.current = target;
    setPlaceholderOpacity(0);
    setTimeout(() => { setPlaceholderAnim(target); setPlaceholderOpacity(1); }, 150);
  };

  useEffect(() => {
    const target = computeTargetPlaceholder();
    if (target === placeholderRef.current) {
      if (placeholderAnim !== target) setPlaceholderAnim(target);
      return;
    }
    startCrossfade(target);
  }, [type, images.length, placeholder, model, computeTargetPlaceholder, placeholderAnim]);

  useEffect(() => {
    if (type === 'creative' && images.length > 1) {
      if (model !== 'quality') setModel('quality');
    }
  }, [images, setModel, model, type]);

  // 🟢 handleSubmit：最简洁可靠的方案
  // 不管 type prop / mesh state 是什么，只要 pendingMeshRef 有值就强制走 modify
  const handleSubmit = async () => {
    // 🔴🔴🔴 调试日志 — 请查看浏览器控制台输出
    console.log('🟡🟡🟡 [handleSubmit] INPUT:', {
      pendingMeshRef: pendingMeshRef.current?.id,
      mesh: mesh?.id,
      type,
      model,
      images: images.map(i => i.id.slice(0,8) + (i.isUploading ? '(uploading)' : '')),
      input: input.slice(0,30),
      hasPendingMesh: pendingMeshRef.current !== null || mesh !== null,
      stlUploadInitiated: stlUploadInitiated, // Log the new flag
    });

    // Determine mesh data and model for the content object
    let meshDataToAdd: Content['mesh'] | null = null;
    let modelForContent: Model;

    // Force modify mode if STL upload was initiated via the flag.
    // This flag is set synchronously when an STL file is detected.
    if (stlUploadInitiated) {
      // Rely on pendingMeshRef for ID if available, as it's set synchronously. Fallback to mesh state.
      // If currentMeshId is null even though the flag is true, it might indicate a race condition.
      // To ensure content.mesh is populated, we'll use a placeholder ID if needed.
      const currentMeshId = pendingMeshRef.current?.id ?? mesh?.id;
      const currentMeshFileType = pendingMeshRef.current?.fileType ?? mesh?.fileType ?? 'stl';

      if (currentMeshId) {
        meshDataToAdd = { id: currentMeshId, fileType: currentMeshFileType };
        modelForContent = 'google/gemini-3.1-pro-preview'; // Force modify model
        console.log('🟢 [handleSubmit] STL upload initiated and mesh ID found. Forcing modify mode.');
      } else {
        // This case implies STL upload was initiated but no mesh ID is available from ref or state.
        // This might be a transient state or an error. We still want to signal 'modify' intent.
        console.log('🟡 [handleSubmit] STL upload initiated, but NO mesh ID found!');
        // Force modify model even if ID is missing, and use a placeholder ID for meshDataToAdd.
        // This ensures content.mesh is added, signaling modify intent to PromptView.
        const placeholderId = crypto.randomUUID(); // Use a placeholder ID
        meshDataToAdd = { id: placeholderId, fileType: currentMeshFileType };
        modelForContent = 'google/gemini-3.1-pro-preview'; // Force modify model
      }
    } else {
      // If no STL upload intent detected, rely on the user's selected type and model.
      console.log('🟡 [handleSubmit] NO STL upload intent detected! Using type prop:', type);
      modelForContent = model; // Use the selected model. If 'creative', it stays 'creative'.
    }

    const hasNoContent = images.length === 0 && !input?.trim() && !meshDataToAdd;
    const hasUploadingImages = images.some((img) => img.isUploading);
    const isMeshUploading = mesh?.isUploading; // Check if the mesh state is still uploading

    // Guard against submitting empty or still-uploading content
    if (hasNoContent || isLoading || hasUploadingImages || isMeshUploading) return;

    // Construct the final content object
    let content: Content = {
      model: modelForContent,
      ...(input.trim() !== '' && { text: input.trim() }),
      ...(images.length > 0 && { images: images.map((img) => img.id) }),
      ...(meshDataToAdd && { mesh: meshDataToAdd }), // Add mesh data if found, crucial for PromptView to detect mesh presence
      ...(meshDataToAdd && meshBoundingBox && { meshBoundingBox }),
      ...(meshDataToAdd && meshFilename && { meshFilename }),
    };

    // Apply creative-specific settings only if NOT in mesh/modify mode (i.e., !meshDataToAdd) AND type is creative.
    // This ensures creative settings are only applied when no mesh is involved and the mode is explicitly creative.
    if (type === 'creative' && !meshDataToAdd) {
      content = {
        ...content,
        ...(shouldShowPolygonControls(model as CreativeModel) && { meshTopology }),
        ...(shouldShowPolygonControls(model as CreativeModel) && { polygonCount: Math.min(polygonCount, maxPolygonCount) }),
      };
    }

    console.log('🔵🔵🔵 [handleSubmit] FINAL CONTENT:', {
      model: content.model,
      hasMesh: !!content.mesh,
      meshId: content.mesh?.id,
      meshFileType: content.mesh?.fileType,
      imagesCount: content.images?.length,
      text: (content.text ?? '').slice(0,30),
    });

    onSubmit(content);
    setInput('');
    setImages([]);
    setMesh(null); // Clear mesh state after submission
    setMeshBoundingBox(null);
    setMeshFilename(null);
    pendingMeshRef.current = null; // Clear pending ref after submit
    setStlUploadInitiated(false); // Reset the flag after submission
  };

  const { mutateAsync: uploadImageAsync } = useMutation({
    mutationFn: async ({ file, id }: { file: File; id: string }) => {
      const { error } = await supabase.storage.from('images').upload(`${conversation.user_id}/${conversation.id}/${id}`, file);
      if (error) throw error;
      console.log(`[uploadImageAsync] Image uploaded to storage: ${id}, DB record deferred`);
      const reader = new FileReader();
      const urlPromise = new Promise((resolve) => { reader.onload = () => { resolve(reader.result as string); }; });
      reader.readAsDataURL(file);
      const url = (await urlPromise) as string;
      return url;
    },
    onError: () => { toast({ title: 'Error', description: 'Failed to upload image', variant: 'destructive' }); },
  });

  const { mutateAsync: uploadMeshAsync } = useMutation({
    mutationFn: async ({ file, id }: { file: File; id: string }) => {
      const fileExtension = getMeshFileType(file.name);
      const { error } = await supabase.storage.from('meshes').upload(`${conversation.user_id}/${conversation.id}/${id}.${fileExtension}`, file);
      if (error) throw error;
      console.log(`[uploadMeshAsync] Mesh uploaded to storage: ${id}.${fileExtension}, DB record deferred`);
      const previewPath = `${conversation.user_id}/${conversation.id}/preview-${id}`;
      const preview = await generatePreview(file, fileExtension);
      if (session?.user.id === conversation.user_id) {
        const response = await fetch(preview);
        const blob = await response.blob();
        const { error: uploadError } = await supabase.storage.from('images').upload(previewPath, blob, { contentType: 'image/png', upsert: true });
        if (uploadError) { console.error('Error uploading preview:', uploadError); return preview; }
        const { data } = await supabase.storage.from('images').createSignedUrl(previewPath, 60 * 60);
        return data?.signedUrl;
      }
      return preview;
    },
    onError: () => { toast({ title: 'Error', description: 'Failed to upload mesh', variant: 'destructive' }); },
  });

  const addItems = async (files: FileList) => {
    const newItems = Array.from(files);
    let hasSmallImages = false, hasLargeImages = false, hasInvalidImages = false, hasInvalidItems = false;
    const MAX_FILE_SIZE = 100 * 1024 * 1024;

    const validImages = await Promise.all(newItems.map(async (file) => {
      if (!file.type.includes('image')) return null;
      if (!VALID_IMAGE_FORMATS.includes(file.type)) { hasInvalidImages = true; return null; }
      if (file.size > MAX_FILE_SIZE) { hasLargeImages = true; return null; }
      return new Promise<File | null>((resolve) => {
        const img = new Image();
        img.src = URL.createObjectURL(file);
        img.onload = () => { if (img.naturalWidth < 256 || img.naturalHeight < 256) { hasSmallImages = true; resolve(null); } else { resolve(file); } URL.revokeObjectURL(img.src); };
        img.onerror = () => { resolve(null); URL.revokeObjectURL(img.src); };
      });
    }));

    const effectiveAddType = newItems.some(f => f.name.toLowerCase().endsWith('.stl')) ? 'modify' : type;
    const validMeshes = newItems.map((file) => {
      if (!isSupportedMeshFile(file.name, effectiveAddType)) return null;
      return file;
    });

    const filteredImages = validImages.filter((img): img is File => img !== null);
    const filteredMeshes = validMeshes.filter((mesh): mesh is File => mesh !== null);

    hasInvalidItems = newItems.length > filteredImages.length + filteredMeshes.length;

    if (hasSmallImages) toast({ title: 'Image too small', description: 'Some images were too small.' });
    else if (hasLargeImages) toast({ title: 'Image too large', description: 'Some images were too large.' });
    else if (hasInvalidImages) toast({ title: 'Invalid image format', description: 'Some images were invalid.' });
    else if (hasInvalidItems) toast({ title: 'Invalid file format', description: 'Some files were not valid formats.' });

    // 🟢 处理 mesh 文件
    filteredMeshes.forEach(async (file) => {
      const tempId = crypto.randomUUID();
      const fileType = getMeshFileType(file.name);

      // 🟢 立即同步设置 pendingMeshRef，保证 handleSubmit 即使立刻被调用也能拿到 mesh
      pendingMeshRef.current = { id: tempId, fileType };
      setMesh({ id: tempId, isUploading: true, source: 'upload', fileType });

      try {
        if ((effectiveAddType === 'parametric' || effectiveAddType === 'modify') && fileType === 'stl') {
          const { geometry, boundingBox } = await parseSTL(file);
          setMeshBoundingBox(boundingBox);
          setMeshFilename(file.name);
          meshFiles.setMeshFile(file.name, file, conversation.id);
          const renders = await renderMultipleAngles(geometry, boundingBox);
          for (const renderBlob of renders) {
            const renderId = crypto.randomUUID();
            const renderFile = new File([renderBlob], `render-${renderId}.png`, { type: 'image/png' });
            const url = URL.createObjectURL(renderBlob);
            setImages((prevImages) => [...prevImages, { id: renderId, isUploading: true, source: 'upload', url }]);
            try {
              const signedUrl = await uploadImageAsync({ file: renderFile, id: renderId });
              URL.revokeObjectURL(url);
              setImages((prevImages) => prevImages.map((img) => img.id === renderId ? { ...img, isUploading: false, url: signedUrl } : img));
            } catch (renderError) {
              console.error('Error uploading render:', renderError);
              setImages((prevImages) => prevImages.filter((img) => img.id !== renderId));
            }
          }
          geometry.dispose();
        }

        const url = await uploadMeshAsync({ file: file, id: tempId });
        setMesh({ id: tempId, isUploading: false, url, source: 'upload', fileType });
        // 🟢 mesh 上传成功后 pendingMeshRef 可清除，mesh state 已是最新
      } catch (error) {
        console.error('❌ Error uploading mesh:', error);
        setMesh(null);
        setMeshBoundingBox(null);
        setMeshFilename(null);
      }
    });

    filteredImages.forEach(async (file) => {
      const tempId = crypto.randomUUID();
      const url = URL.createObjectURL(file);
      setImages((prevImages) => [...prevImages, { id: tempId, isUploading: true, source: 'upload', url }]);
      try {
        const signedUrl = await uploadImageAsync({ file, id: tempId });
        URL.revokeObjectURL(url);
        setImages((prevImages) => prevImages.map((img) => img.id === tempId ? { ...img, isUploading: false, url: signedUrl } : img));
      } catch (error) {
        console.error('Error uploading image:', error);
        setImages((prevImages) => prevImages.filter((img) => img.id !== tempId));
      }
    });
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSubmit(); }
  };

  const handlePaste = (event: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const files = event.clipboardData.files;
    if (files && files.length > 0) { event.preventDefault(); addItems(files); }
  };

  const handleDrop = async (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const droppedFiles = event.dataTransfer?.files;
    let shouldAddItems = false;
    const target = event.target as Node;
    if (topDropZoneRef.current?.contains(target) || textAreaContainerZoneRef.current?.contains(target)) shouldAddItems = true;
    if (shouldAddItems && droppedFiles && droppedFiles.length > 0) await addItems(droppedFiles);
    setIsDragging(false);
    setIsDragHover(false);
  };

  const handleItemsChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = event.target.files;
    if (selectedFiles && selectedFiles.length > 0) {
      const hasSTL = Array.from(selectedFiles).some(
        f => f.name.toLowerCase().endsWith('.stl')
      );
      if (hasSTL) {
        // 🟢 检测到 STL → 立即设置 pendingMeshRef + 通知父组件切换模式
        const tempId = crypto.randomUUID();
        pendingMeshRef.current = { id: tempId, fileType: 'stl' };
        onTypeChange?.('modify');
        setStlUploadInitiated(true); // Set the flag if STL detected via general file input
        console.log('[handleItemsChange] STL detected, setStlUploadInitiated to true.');
      }
      addItems(selectedFiles);
    }
    if (selectedFiles) (event.target as HTMLInputElement).value = '';
  };

  // 🟢 STL 上传处理：切换到 modify 模式，同步设置 pendingMeshRef
  const handleSTLFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = event.target.files;
    if (selectedFiles && selectedFiles.length > 0) {
      const stlFiles = Array.from(selectedFiles).filter(file => file.name.toLowerCase().endsWith('.stl'));
      if (stlFiles.length > 0) {
        // 🟢 立即生成 tempId 并设置 pendingMeshRef，不等 addItems
        const tempId = crypto.randomUUID();
        pendingMeshRef.current = { id: tempId, fileType: 'stl' };
        // 通知父组件切换到 modify 模式
        onTypeChange?.('modify');
        setStlUploadInitiated(true); // Set the flag to indicate STL upload intent
        console.log('handleSTLFileChange: STL detected, setStlUploadInitiated to true.');
        addItems(stlFiles as unknown as FileList);
      } else {
        toast({ title: 'Invalid file type', description: 'Please select an STL file', variant: 'destructive' });
      }
    }
    if (event.target) event.target.value = '';
  };

  const handleMeshRemoved = async () => {
    if (mesh?.source === 'upload') {
      try {
        const fileExtension = mesh.fileType || 'glb';
        await Promise.all([
          supabase.storage.from('meshes').remove([`${session?.user?.id}/${conversation.id}/${mesh.id}.${fileExtension}`]),
          supabase.storage.from('images').remove([`${session?.user?.id}/${conversation.id}/preview-${mesh.id}`]),
        ]);
      } catch (error) { console.error('Error removing mesh:', error); }
    }
    setMesh(null);
  };

  const handleImageRemoved = async (image: MessageItem) => {
    if (!image.isUploading) {
      if (image.source === 'upload') {
        try {
          await supabase.storage.from('images').remove([`${session?.user?.id}/${conversation.id}/${image.id}`]);
        } catch (error) { console.error('Error removing image:', error); }
      }
      setImages((prevImages) => prevImages.filter((img) => img.id !== image.id));
    }
  };

  const generatePrompt = async () => {
    if (isGeneratingPrompt) return;
    setIsGeneratingPrompt(true);
    try {
      const { data, error } = await supabase.functions.invoke('prompt-generator', { method: 'POST', body: { existingText: input.trim() || null, type: type } });
      if (error) throw error;
      if (!data?.prompt) throw new Error('No prompt generated');
      setInput(data.prompt);
    } catch (error) {
      console.error('Error generating prompt:', error);
      toast({ title: 'Error', description: 'Failed to generate prompt', variant: 'destructive' });
    } finally { setIsGeneratingPrompt(false); }
  };

  useEffect(() => {
    const preventDefaults = (e: DragEvent) => e.preventDefault();
    const handleDragEnter = (e: DragEvent) => { e.preventDefault(); setIsDragging(true); setIsDragHover(false); };
    const handleDragLeave = (e: DragEvent) => { e.preventDefault(); if ((e as unknown as { relatedTarget: Node | null }).relatedTarget === null) { setIsDragging(false); setIsDragHover(false); } };
    const handleDropGlobal = async (e: DragEvent) => {
      if (e.defaultPrevented) return;
      e.preventDefault();
      setIsDragging(false);
      setIsDragHover(false);
    };
    window.addEventListener('dragenter', handleDragEnter);
    window.addEventListener('dragover', preventDefaults);
    window.addEventListener('dragleave', handleDragLeave);
    window.addEventListener('drop', handleDropGlobal);
    return () => {
      window.removeEventListener('dragenter', handleDragEnter);
      window.removeEventListener('dragover', preventDefaults);
      window.removeEventListener('dragleave', handleDragLeave);
      window.removeEventListener('drop', handleDropGlobal);
    };
  }, []);

  useEffect(() => {
    if (images.length === 0 && mesh === null) {
      if (isDragging) {
        setDropMessageOpacityClass('opacity-100');
        setDropMessageTransitionClass('transition-opacity duration-200 ease-in-out');
      } else {
        if (prevIsDraggingRef.current) {
          setDropMessageTransitionClass('transition-opacity duration-200 ease-in-out');
          setDropMessageOpacityClass('opacity-0 pointer-events-none');
        } else {
          setDropMessageTransitionClass('');
          setDropMessageOpacityClass('opacity-0 pointer-events-none');
        }
      }
    } else {
      setDropMessageTransitionClass('');
      setDropMessageOpacityClass('opacity-0 pointer-events-none');
    }
    prevIsDraggingRef.current = isDragging;
  }, [isDragging, images.length, mesh]);

  return (
    <div className="group relative" onDrop={handleDrop} onDragEnter={(event) => { event.preventDefault(); setIsDragging(true); }} onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }} onDragLeave={(event) => { event.preventDefault(); if (!event.currentTarget.contains(event.relatedTarget as Node)) setIsDragHover(false); }} onClick={() => { onFocus?.(); textareaRef.current?.focus(); }}>
      <div ref={topDropZoneRef}
        className={cn('mx-auto flex w-[95%] min-w-52 overflow-hidden rounded-t-xl border-x-2 border-t-2', 'transition-[height,opacity,border-color,background-color] duration-200 ease-in-out',
          disabled ? 'h-0 border-transparent bg-transparent opacity-0'
            : !isDragging && images.length === 0 && mesh === null ? 'h-0 border-transparent bg-transparent opacity-0'
            : isDragging ? isDragHover ? 'h-20 border-[#00A6FF] bg-[rgba(0,166,255,0.24)] opacity-100' : 'h-20 border-[#0077B7] bg-[rgba(0,166,255,0.12)] opacity-100'
            : images.length > 0 || mesh !== null ? 'h-20 border-adam-neutral-700 bg-adam-neutral-950 opacity-100' : 'h-0 border-transparent bg-transparent opacity-0')}
        onDragEnter={(event) => { if (isDragging) { event.preventDefault(); setIsDragHover(true); } }}
        onDragOver={(event) => { if (isDragging) { event.preventDefault(); setIsDragHover(true); } }}
        onDragLeave={(event) => { if (isDragging) { event.preventDefault(); if (!event.currentTarget.contains(event.relatedTarget as Node)) setIsDragHover(false); } }}>
        {!disabled && <>
          {isDragging && (images.length > 0 || mesh !== null) ? (
            <div className="flex h-full w-full flex-row items-center justify-center gap-2">
              <Images className="h-5 w-5" style={{ color: isDragHover ? '#00A6FF' : 'rgba(0, 166, 255, 0.85)' }} />
              <p className="text-sm font-normal" style={{ color: isDragHover ? '#00A6FF' : 'rgba(0, 166, 255, 0.85)' }}>Add more images here</p>
            </div>
          ) : images.length === 0 && mesh === null ? (
            <div className={cn('flex h-full w-full flex-row items-center justify-center gap-2', dropMessageTransitionClass, dropMessageOpacityClass)}>
              <Images className="h-5 w-5" style={{ color: isDragHover ? '#00A6FF' : 'rgba(0, 166, 255, 0.85)' }} />
              <p className="text-sm font-normal" style={{ color: isDragHover ? '#00A6FF' : 'rgba(0, 166, 255, 0.85)' }}>Drop images and 3D models here</p>
            </div>
          ) : (images.length > 0 || mesh !== null) && (
            <div className={cn('flex w-full items-center gap-4 overflow-x-auto overflow-y-hidden p-4', isDragging && (images.length > 0 || mesh !== null) ? 'opacity-60' : 'opacity-100', 'transition-opacity duration-150')}>
              <AnimatePresence>
                {mesh && (
                  <motion.div key={`mesh-${mesh.id}`} className="relative h-12 w-12 flex-shrink-0" variants={itemAnimationVariants} initial="initial" animate="animate" exit="exit" layout>
                    <div className="absolute inset-0 flex items-center justify-center rounded-md bg-black/70 p-1">
                      <span className="text-xs text-white truncate max-w-full" title={meshFilename}>{meshFilename || 'STL'}</span>
                    </div>
                    {mesh.url && <img src={mesh.url} alt="Mesh" className="h-12 w-12 rounded-md object-cover" />}
                    {mesh.isUploading && <div className="absolute inset-0 flex items-center justify-center rounded-md bg-black/50"><Loader2 className="h-4 w-4 animate-spin text-white" /></div>}
                    {!mesh.isUploading && <div className="absolute bottom-[-0.50rem] right-[-0.50rem] rounded-full border border-adam-neutral-500 bg-adam-neutral-500 text-white transition-colors duration-200 hover:border-adam-neutral-700 hover:bg-adam-neutral-700"><Box className="h-4 w-4 text-white" /></div>}
                    <button onClick={handleMeshRemoved} disabled={mesh.isUploading}
                      className={cn('absolute right-[-0.50rem] top-[-0.50rem] rounded-full border border-adam-neutral-500 bg-adam-neutral-500 text-white transition-colors duration-200 hover:border-adam-neutral-700 hover:bg-adam-neutral-700', mesh.isUploading && 'opacity-50')}>
                      <CircleX className="h-4 w-4 stroke-[1.5]" />
                    </button>
                  </motion.div>
                )}
                {images.map((image) => (
                  <motion.div key={`image-${image.id}`} className="relative h-12 w-12 flex-shrink-0" variants={itemAnimationVariants} initial="initial" animate="animate" exit="exit" layout>
                    <img src={image.url} alt="Image" className="h-12 w-12 rounded-md object-cover" />
                    {image.isUploading && <div className="absolute inset-0 flex items-center justify-center rounded-md bg-black/50"><Loader2 className="h-4 w-4 animate-spin text-white" /></div>}
                    <button onClick={() => handleImageRemoved(image)} disabled={image.isUploading}
                      className={cn('absolute right-[-0.50rem] top-[-0.50rem] rounded-full border border-adam-neutral-500 bg-adam-neutral-500 text-white transition-colors duration-200 hover:border-adam-neutral-700 hover:bg-adam-neutral-700', image.isUploading && 'opacity-50')}>
                      <CircleX className="h-4 w-4 stroke-[1.5]" />
                    </button>
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          )}
        </>}
      </div>
      <div ref={textAreaContainerZoneRef}
        className={cn('relative rounded-2xl border-2',
          isFocused ? 'border-adam-blue shadow-[inset_0px_0px_8px_0px_rgba(0,0,0,0.08)]' : 'border-adam-neutral-700 shadow-[inset_0px_0px_8px_0px_rgba(0,0,0,0.08)] hover:border-adam-neutral-400',
          'bg-adam-background-2 transition-all duration-300')}
        onDragEnter={(event) => { if (isDragging) { event.preventDefault(); setIsDragHover(true); }}}
        onDragOver={(event) => { if (isDragging) { event.preventDefault(); setIsDragHover(true); }}}
        onDragLeave={(event) => { if (isDragging) { event.preventDefault(); if (!event.currentTarget.contains(event.relatedTarget as Node)) setIsDragHover(false); }}}>
        <div className="flex select-none items-center justify-between p-2">
          <Avatar className="h-8 w-8">
            <div className="h-full w-full p-1.5">
              <img src={`${import.meta.env.BASE_URL}/Adam-Logo.png`} alt="Adam Logo" className="h-full w-full object-contain" />
            </div>
          </Avatar>
          <div className="relative grid w-full">
            <Textarea disabled={isLoading || disabled} value={input} ref={textareaRef} translate="no"
              onKeyDown={handleKeyDown} onPaste={handlePaste} onBlur={() => setIsFocused(false)} onFocus={() => setIsFocused(true)}
              onChange={(e) => { setInput(e.target.value); }}
              placeholder={placeholderAnim}
              className="hide-scrollbar z-40 block h-auto min-h-0 w-full resize-none overflow-hidden whitespace-pre-line break-words border-none bg-adam-neutral-800 bg-transparent px-3 py-2 text-base text-adam-text-primary outline-none transition-all duration-500 placeholder:text-adam-text-secondary placeholder:opacity-[var(--placeholder-opacity)] placeholder:transition-all placeholder:duration-300 placeholder:ease-in-out hover:placeholder:blur-[0.2px] focus:border-0 focus:shadow-none focus:outline-none focus:ring-0 focus-visible:outline-none focus-visible:ring-0 focus-visible:ring-offset-0 dark:text-gray-200 sm:px-4 sm:text-sm"
              style={{ '--placeholder-opacity': placeholderOpacity, gridArea: '1 / -1' } as React.CSSProperties} rows={1} />
            <div className="pointer-events-none col-start-1 row-start-1 w-full overflow-hidden whitespace-pre-wrap break-words px-3 py-2 text-sm opacity-0 sm:px-4" style={{ gridArea: '1 / -1' }}><span>{input}</span><br /></div>
          </div>
          {showPromptGenerator && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="ghost" size="icon" className="h-8 w-8 rounded-full hover:bg-adam-neutral-800"
                  onClick={(e) => { e.stopPropagation(); generatePrompt(); }} disabled={isGeneratingPrompt || isLoading || disabled}>
                  {isGeneratingPrompt ? <Loader2 className="h-4 w-4 animate-spin text-adam-blue" /> : <Wand2 className="h-4 w-4 text-gray-400 transition-colors duration-200 hover:text-white" />}
                </Button>
              </TooltipTrigger>
              <TooltipContent>{input.trim() ? 'Enhance Prompt' : 'Generate Prompt'}</TooltipContent>
            </Tooltip>
          )}
        </div>
        <div className="flex items-center justify-between border-t border-[#2a2a2a] p-3">
          <div className="flex items-center gap-1">
            {/* 图片/通用文件上传按钮 */}
            <div className="transition-all duration-300 ease-out pointer-events-auto scale-100 opacity-100">
              <Button variant="outline" className="flex h-8 w-8 items-center gap-2 rounded-lg border border-[#2a2a2a] bg-adam-background-2 p-0 text-sm text-adam-text-secondary hover:bg-adam-bg-secondary-dark"
                onClick={(e) => {
                  e.stopPropagation();
                  const input = document.createElement('input');
                  input.type = 'file';
                  input.accept = `${VALID_IMAGE_FORMATS.join(', ')}, ${type === 'creative' ? SUPPORTED_MESH_EXTENSIONS.join(', ') : '.stl'}`;
                  input.onchange = (event) => { handleItemsChange(event as unknown as ChangeEvent<HTMLInputElement>); };
                  input.click();
                }} disabled={disabled}>
                <ImagePlus className="h-5 w-5" />
              </Button>
            </div>
            {/* 🟢 STL 专用上传按钮 → 自动进入 modify 模式 */}
            <div className="transition-all duration-300 ease-out pointer-events-auto scale-100 opacity-100">
              <Tooltip>
                <TooltipTrigger asChild>
                  <label htmlFor="stl-upload"
                    className={`flex h-8 w-8 items-center justify-center rounded-lg border border-[#2a2a2a] bg-adam-background-2 text-sm transition-colors cursor-pointer hover:bg-adam-bg-secondary-dark`}>
                    <STLLoadIcon className="h-5 w-5 text-adam-text-secondary" />
                  </label>
                </TooltipTrigger>
                <TooltipContent>上传 STL 文件（自动切换到 modify 模式）</TooltipContent>
              </Tooltip>
              <input id="stl-upload" type="file" accept=".stl" multiple onChange={handleSTLFileChange} className="hidden" disabled={disabled} />
            </div>
            {/* 🟢 Mesh/Creative 模式切换按钮 */}
            {onTypeChange && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button variant="outline" className={cn('flex h-8 items-center gap-1.5 rounded-lg border border-[#2a2a2a] bg-adam-background-2 px-2 text-sm transition-colors',
                    type === 'creative' ? 'border-adam-blue/50 bg-adam-blue/10 text-adam-blue' : 'text-adam-text-secondary hover:bg-adam-bg-secondary-dark')}
                    onClick={(e) => {
                      e.stopPropagation();
                      // Mesh 按钮：parametric ↔ creative 循环
                      if (type === 'parametric') {
                        onTypeChange('creative');
                      } else if (type === 'creative') {
                        onTypeChange('parametric');
                      } else {
                        // modify → parametric
                        onTypeChange('parametric');
                      }
                    }}>
                    <Box className="h-4 w-4" />
                    <span className="hidden text-xs lg:inline">Mesh</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>{type === 'parametric' ? 'Switch to Creative mode' : 'Switch to Parametric mode'}</TooltipContent>
              </Tooltip>
            )}
            {type === 'creative' && shouldShowQuadsControls(model) && (
              <QuadsButton meshTopology={meshTopology} showFullLabels={showFullLabels} isLoading={isLoading} disabled={disabled}
                onToggle={() => handleMeshTopologyChange(meshTopology === 'quads' ? 'polys' : 'quads')} />
            )}
            {type === 'creative' && shouldShowQuadsControls(model) && (
              <PolygonButton polygonCount={polygonCount} meshTopology={meshTopology} model={model} showFullLabels={showFullLabels}
                isLoading={isLoading} disabled={disabled || false}
                onPolygonCountChange={setPolygonCountForCurrentModel} onReset={resetPolygonCount} />
            )}
          </div>
          <div className="flex items-center gap-2">
            <ModelSelector disabled={isLoading || disabled} models={memoizedModels} selectedModel={model}
              onModelChange={setModel} type={type} focused={isFocused} />
            {isLoading && stopGenerating ? (
              <Tooltip>
                <TooltipTrigger asChild>
                  <button onClick={stopGenerating}
                    className="flex h-8 w-8 transform items-center justify-center rounded-lg bg-adam-neutral-700 p-1 text-white transition-all duration-300 hover:scale-105 hover:bg-adam-blue/90 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:scale-100 disabled:hover:bg-adam-blue">
                    <Square className="h-5 w-5 fill-white" />
                  </button>
                </TooltipTrigger>
                <TooltipContent>Stop generation</TooltipContent>
              </Tooltip>
            ) : (
              <button onClick={() => { handleSubmit(); }}
                className={cn('flex h-8 w-8 transform items-center justify-center rounded-lg bg-adam-neutral-700 p-1 text-white transition-all duration-300 hover:scale-105 hover:bg-adam-blue/90 disabled:opacity-50 disabled:hover:scale-100 disabled:hover:bg-adam-blue',
                  images.some((img) => img.isUploading) && 'opacity-50')}
                disabled={((images.length === 0 && !input?.trim()) && !mesh) || isLoading || images.some((img) => img.isUploading) || mesh?.isUploading || disabled}>
                <ArrowUp className="h-5 w-5" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default TextAreaChat;
