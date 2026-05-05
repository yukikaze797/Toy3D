import { useCurrentMessage } from '@/contexts/CurrentMessageContext';
import { cn } from '@/lib/utils';
import Loader from '@/components/viewer/Loader';
import { OpenSCADPreview } from './OpenSCADViewer';
import OpenSCADError from '@/lib/OpenSCADError';
import { MeshPreview } from './MeshPreview';
import { useItemSelection } from '@/hooks/useItemSelection';

interface ParametricPreviewSectionProps {
  isLoading: boolean;
  color: string;
  onOutputChange?: (output: Blob | undefined) => void;
  fixError?: (error: OpenSCADError) => void;
  isMobile?: boolean;
}

export function ParametricPreviewSection({
  isLoading,
  color,
  onOutputChange,
  fixError,
  isMobile,
}: ParametricPreviewSectionProps) {
  const { currentMessage: message } = useCurrentMessage();
  const { mesh: selectedMesh } = useItemSelection();

  // Determine current active mesh source
  const hasArtifact = !!message?.content.artifact?.code;
  
  // Decide which mesh ID to use for the fallback/initial view
  // selectedMesh (the one in the uploader) should always be prioritized
  const meshId = selectedMesh?.id || message?.content.mesh?.id;
  const isMeshValid = !!meshId && (!selectedMesh || !selectedMesh.isUploading);

  return (
    <div className="relative flex h-full w-full items-center justify-center bg-adam-neutral-700 overflow-hidden">
      {/* Priority 1: Final reconstructed model (Artifact) */}
      {hasArtifact && !selectedMesh ? (
        <div className="h-full w-full">
          <OpenSCADPreview
            scadCode={message.content.artifact!.code}
            color={color}
            onOutputChange={onOutputChange}
            fixError={fixError}
          />
        </div>
      ) : isMeshValid ? (
        /* Priority 2: Original STL model (either just uploaded or from history) */
        <div className="relative h-full w-full">
          <MeshPreview meshId={meshId!} />
          {isLoading && (
            <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-black/30 backdrop-blur-[2px]">
               <Loader message="Reconstructing model..." />
            </div>
          )}
        </div>
      ) : isLoading ? (
        /* Priority 3: General Loading state */
        <div
          className={`flex h-full w-full items-center justify-center ${isMobile ? 'pb-20 pt-0' : ''}`}
        >
          <Loader message="Preparing model..." />
        </div>
      ) : (
        /* Priority 4: Empty state */
        <div className="flex flex-col items-center justify-center gap-2 text-adam-text-secondary">
          <p>Upload an STL model to begin</p>
        </div>
      )}
    </div>
  );
}
