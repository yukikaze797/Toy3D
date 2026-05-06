import { createContext, useContext, useRef, useCallback } from 'react';

interface MeshFileEntry {
  name: string;
  blob: Blob;
  /** 这条 STL 属于哪个会话（用于新对话清空旧文件） */
  conversationId: string;
}

interface MeshFilesContextType {
  // Store a mesh file by filename
  setMeshFile: (filename: string, content: Blob, conversationId?: string) => void;
  // Get a mesh file by filename
  getMeshFile: (filename: string) => Blob | undefined;
  // Check if a mesh file exists
  hasMeshFile: (filename: string) => boolean;
  // Clear all mesh files for a specific conversation (returns true if any were cleared)
  clearConversationFiles: (conversationId: string) => boolean;
  // Get all stored filenames (for modify analysis lookup)
  getAllFilenames: () => string[];
  // Get the STL file matching a specific filename (exact match)
  getSTLFileByName: (filename: string) => { name: string; blob: Blob } | undefined;
  // Get the latest STL file for a given conversation (by insertion order, last wins)
  getLatestSTLFile: () => { name: string; blob: Blob } | undefined;
}

export const MeshFilesContext = createContext<MeshFilesContextType | undefined>(
  undefined,
);

export function MeshFilesProvider({ children }: { children: React.ReactNode }) {
  // Use ref to avoid re-renders when files are added
  const meshFilesRef = useRef<Map<string, MeshFileEntry>>(new Map());

  const setMeshFile = useCallback((filename: string, content: Blob, conversationId?: string) => {
    console.log(`[MeshFiles] Storing: "${filename}" (${content.size} bytes)`);
    meshFilesRef.current.set(filename, {
      name: filename,
      blob: content,
      conversationId: conversationId || 'default',
    });
  }, []);

  const getMeshFile = useCallback((filename: string): Blob | undefined => {
    return meshFilesRef.current.get(filename)?.blob;
  }, []);

  const hasMeshFile = useCallback((filename: string): boolean => {
    return meshFilesRef.current.has(filename);
  }, []);

  const getAllFilenames = useCallback((): string[] => {
    return Array.from(meshFilesRef.current.keys());
  }, []);

  const getSTLFileByName = useCallback((filename: string): { name: string; blob: Blob } | undefined => {
    const entry = meshFilesRef.current.get(filename);
    if (!entry) return undefined;
    return { name: entry.name, blob: entry.blob };
  }, []);

  const getLatestSTLFile = useCallback((): { name: string; blob: Blob } | undefined => {
    // Map 保持插入顺序，取最后一个
    let latest: MeshFileEntry | undefined;
    for (const entry of meshFilesRef.current.values()) {
      if (entry.name.toLowerCase().endsWith('.stl')) {
        latest = entry;
      }
    }
    return latest ? { name: latest.name, blob: latest.blob } : undefined;
  }, []);

  const clearConversationFiles = useCallback((conversationId: string): boolean => {
    let cleared = false;
    for (const [key, entry] of meshFilesRef.current.entries()) {
      if (entry.conversationId === conversationId) {
        meshFilesRef.current.delete(key);
        cleared = true;
      }
    }
    if (cleared) {
      console.log(`[MeshFiles] Cleared all files for conversation: ${conversationId}`);
    }
    return cleared;
  }, []);

  return (
    <MeshFilesContext.Provider
      value={{
        setMeshFile,
        getMeshFile,
        hasMeshFile,
        getAllFilenames,
        getSTLFileByName,
        getLatestSTLFile,
        clearConversationFiles,
      }}
    >
      {children}
    </MeshFilesContext.Provider>
  );
}

export function useMeshFiles() {
  const context = useContext(MeshFilesContext);
  if (context === undefined) {
    throw new Error('useMeshFiles must be used within a MeshFilesProvider');
  }
  return context;
}
