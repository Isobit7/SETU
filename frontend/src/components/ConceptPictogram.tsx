import React from 'react';
import {
  AlertTriangle,
  Banknote,
  BookOpen,
  Briefcase,
  CreditCard,
  CupSoda,
  Droplets,
  FileSignature,
  Hand,
  HeartPulse,
  Hospital,
  Landmark,
  Pill,
  ShieldAlert,
  Smartphone,
  Stethoscope,
  User,
  Utensils,
} from 'lucide-react';

interface ConceptPictogramProps {
  concept: string;
  size?: number;
  className?: string;
}

/** Semantic pictogram icon for Show-and-Sign detected objects and Domain quick-picks. */
export const ConceptPictogram: React.FC<ConceptPictogramProps> = ({
  concept,
  size = 15,
  className = '',
}) => {
  const key = concept.trim().toUpperCase();

  if (key.includes('WATER') || key.includes('BOTTLE')) {
    return <Droplets size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('CUP') || key.includes('GLASS') || key.includes('DRINK')) {
    return <CupSoda size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('MEDICINE') || key.includes('PILL') || key.includes('TABLET')) {
    return <Pill size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('DOCTOR') || key.includes('NURSE')) {
    return <Stethoscope size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('HOSPITAL') || key.includes('CLINIC')) {
    return <Hospital size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('PAIN') || key.includes('FEVER') || key.includes('BREATH') || key.includes('ALLERG')) {
    return <HeartPulse size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('EMERGENCY') || key.includes('ACCIDENT')) {
    return <ShieldAlert size={size} className={className} aria-hidden="true" />;
  }
  if (key === 'HELP' || key.includes('URGENT')) {
    return <AlertTriangle size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('BANK') || key.includes('LOAN') || key.includes('ACCOUNT')) {
    return <Landmark size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('MONEY') || key.includes('CASH') || key.includes('DEPOSIT') || key.includes('WITHDRAW') || key.includes('TRANSFER') || key.includes('PAY') || key.includes('BALANCE')) {
    return <Banknote size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('ATM') || key.includes('CARD') || key.includes('PIN')) {
    return <CreditCard size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('SIGNATURE') || key.includes('CHECK') || key.includes('RECEIPT')) {
    return <FileSignature size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('PHONE') || key.includes('MOBILE')) {
    return <Smartphone size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('BOOK') || key.includes('PASSPORT') || key.includes('ID')) {
    return <BookOpen size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('FOOD') || key.includes('EAT')) {
    return <Utensils size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('BAG') || key.includes('WORK')) {
    return <Briefcase size={size} className={className} aria-hidden="true" />;
  }
  if (key.includes('PERSON') || key.includes('MOTHER') || key.includes('FATHER')) {
    return <User size={size} className={className} aria-hidden="true" />;
  }
  return <Hand size={size} className={className} aria-hidden="true" />;
};
